using HybridPlasmaPIC, Test, Main.TestSupport
using Serialization: serialize
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)

resident(a::Array{T,D}) where {D,T} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
resident(ps::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(resident, ps.x),
    map(resident, ps.v),
    resident(ps.weight),
    resident(ps.id),
    resident(ps.tag),
    ps.q,
    ps.m,
)

function population(n::NTuple{D}, L::NTuple{D,T}, k, count) where {D,T}
    ps = ParticleSet{D,T}(count; q = T(k), m = T(k^2 + 1))
    for i = 1:count
        j = mod1(i, prod(n))
        I = CartesianIndices(n)[j]
        for d = 1:D
            x = (I[d] - 1 + mod((i + 7d) * k, 13) / 16) * (L[d] / n[d])
            ps.x[d][i] = i == 1 && k == 2 ? prevfloat(L[d]) : T(x)
        end
        ps.v[1][i] = T(1.5 + cospi(i / 3) / 4) / 64
        ps.v[2][i] = T(1.5 + sinpi(i / 4) / 4) / 64
        ps.v[3][i] = -T(1.5 + i / (8count)) / 64
        ps.weight[i] = T(prod(L) * (1 + mod(i, 4) / 32) / (k^3 * count))
        ps.id[i] = 1000 * k + i
        ps.tag[i] = k
    end
    return ps
end

function cartesian_case(
    n,
    T,
    shape;
    NB = 1,
    closure = IsothermalElectrons(T(1 / 16)),
    η = 0.0,
    ηH = 0.0,
    mixture = false,
    polytropic_power = nothing,
)
    D = length(n)
    L = ntuple(d -> T(n[d] * (1 + d / 8)), D)
    counts = iszero(η) || mixture ? (2prod(n), prod(n) + 1, 0) : (2prod(n),)
    hosts = [population(n, L, k, count) for (k, count) in enumerate(counts)]
    if (mixture || closure isa Union{EvolvingElectrons,CGLElectrons}) && shape isa NGP
        # Cover every grid node with the first row of markers. The second
        # row keeps the original fractional offsets.
        for (i, I) in enumerate(CartesianIndices(n)), d = 1:D
            hosts[1].x[d][i] = T(I[d] - 1) * (L[d] / n[d])
        end
    end
    g = FourierGrid(n, L)
    model = HybridModel(closure; η, ηH)
    dissipative = !iszero(η) || !iszero(ηH)
    serial = HybridStepper(g, model, shape, 0)
    B = ntuple(3) do c
        axis = mod1(c + 1, D)
        [
            T(
                (c == 1) / 2 +
                (axis == c ? 0 : sinpi(2 * (I[axis] - 1) / n[axis]) / 32 + (-1)^I[axis] / 128),
            ) for I in CartesianIndices(n)
        ]
    end
    dt = T(1 / 128)
    drag = mixture ? (; species_drag = :charge_weighted) : (;)
    live =
        closure isa Union{
            EvolvingElectrons,
            ConductingElectrons,
            FieldAlignedConductingElectrons,
            FluxLimitedConductingElectrons,
            FieldAlignedFluxLimitedConductingElectrons,
            FieldAlignedSpitzerConductingElectrons,
        }
    pe =
        [T(1 / 4 + sum(sinpi(2 * (I[d] - 1) / n[d]) for d = 1:D) / 64) for I in CartesianIndices(n)]
    pressure_input = live ? (; pe = resident(pe)) : (;)
    make(rows) = cuda_hybrid_stepper(
        n,
        L,
        model,
        map(resident, rows);
        dt,
        shape,
        NB,
        B = map(resident, B),
        polytropic_power,
        drag...,
        pressure_input...,
    )
    st = init!(make(hosts))
    foreach(copyto!, serial.fields.B, B)
    live && copyto!(serial.fields.pe, pe)
    init!(serial, hosts)
    atol = T === Float32 ? T(64) * eps(T) : 2e-10
    close(a, b) = maximum(abs, a .- b; init = zero(T)) <= atol
    function compare(st)
        s = cuda_hybrid_host_snapshot(st)
        @test (s.step, s.time) == (serial.step[], serial.time[])
        for (a, b) in zip(s.species, hosts)
            @test all(map(close, (a.x..., a.v...), (b.x..., b.v...)))
            @test (a.weight, a.id, a.tag) == (b.weight, b.id, b.tag)
        end
        for name in (:B, :E, :ui, :J)
            @test all(map(close, getproperty(s.fields, name), getproperty(serial.fields, name)))
        end
        @test close(s.fields.n, serial.fields.n)
        if closure isa CGLElectrons
            # On the CPU pe also serves as CGL differentiation scratch.
            b = s.gyrotropic.fields.magnitude
            @test close(s.fields.pe, closure.Cperp .* s.fields.n .* b)
            @test close(s.gyrotropic.fields.parallel, closure.Cpar .* s.fields.n .^ 3 ./ b .^ 2)
            @test all(map(close, s.fields.gradp, serial.fields.pforce))
        else
            @test close(s.fields.pe, serial.fields.pe)
        end
        @test eltype(s.fields.n) === T
        return s
    end
    compare(st)
    for h in (dt, dt / 2)
        @test step!(st; dt = h) === st
        step!(serial, hosts, h; NB)
        s = compare(st)
        @test (s.last_dt, s.velocity_offset) == (h, -h / 2)
    end
    report = cuda_hybrid_host_diagnostics(st)
    f = serial.fields
    expected = energy_budget(hosts, f.B, f.n, model.closure, g; pe = live ? f.pe : nothing)
    @test collect(values(report.energy)) ≈ collect(values(expected)) atol = atol rtol = atol
    @test report.divergence_max <= atol
    saved = cuda_hybrid_host_snapshot(st)
    if polytropic_power === :scaled
        @test saved.schema === (mixture ? 19 : dissipative ? 18 : 17)
        law = saved.configuration.pressure
        @test law.gamma === closure.γ
        @test law.policy === :scaled_power_v1
        Q = Rational{BigInt}
        exact = sum(Q, saved.fields.pe) * prod(Q, g.dx) / (Q(law.gamma) - 1)
        @test report.represented_electron_internal_exact == exact
        @test report.represented_electron_internal === T(exact)
        for (p, density) in zip(saved.fields.pe, saved.fields.n)
            expected =
                T(BigFloat(closure.pe0) * (BigFloat(density) / closure.n0)^BigFloat(closure.γ))
            @test abs(p - expected) <= 3eps(expected)
        end
    elseif closure isa PolytropicElectrons
        @test saved.schema === (mixture ? 6 : dissipative ? 4 : 2)
        @test saved.configuration.pressure.gamma === T(2)
        exact = sum(Rational{BigInt}, saved.fields.pe) * prod(Rational{BigInt}, g.dx)
        @test report.represented_electron_internal_exact == exact
        @test report.represented_electron_internal === T(exact)
        for (p, density) in zip(saved.fields.pe, saved.fields.n)
            expected = T(BigFloat(closure.pe0) * (BigFloat(density) / closure.n0)^2)
            @test abs(p - expected) <= 3eps(expected)
        end
    elseif closure isa CGLElectrons
        @test saved.schema === 14
        Q = Rational{BigInt}
        exact =
            prod(Q, g.dx) * (sum(Q, saved.fields.pe) + sum(Q, saved.gyrotropic.fields.parallel) / 2)
        @test report.represented_electron_internal_exact == exact
        @test report.represented_electron_internal === T(exact)
        @test report.cgl_divergence_max == map(x -> maximum(abs, x), saved.fields.gradp)
        @test report.cgl_invariants.parallel_max_defect_exact <= 8eps(T) * closure.Cpar
        @test report.cgl_invariants.perpendicular_max_defect_exact <= 8eps(T) * closure.Cperp
    elseif live
        expected_schema = if closure isa EvolvingElectrons
            7
        elseif closure isa ConductingElectrons
            8
        elseif closure isa FieldAlignedConductingElectrons
            9
        elseif closure isa FluxLimitedConductingElectrons
            closure.conductivity === :constant ? 10 : 11
        elseif closure isa FieldAlignedFluxLimitedConductingElectrons
            12
        else
            13
        end
        @test saved.schema === expected_schema
        @test saved.configuration.adiabatic.gamma === closure.γ
        @test minimum(saved.fields.pe) > 0 && saved.fields.pe != pe
        exact =
            sum(Rational{BigInt}, saved.fields.pe) * prod(Rational{BigInt}, g.dx) /
            (Rational{BigInt}(closure.γ) - 1)
        @test report.represented_electron_internal_exact == exact
        @test report.represented_electron_internal === T(exact)
    else
        @test saved.schema === (mixture ? 5 : dissipative ? 3 : 1)
    end
    @test step!(st; dt = 0) === st
    @test_throws ArgumentError step!(st; dt = -dt)
    @test isequal(saved, cuda_hybrid_host_snapshot(st))
    in_directory() do dir
        raw = joinpath(dir, "raw")
        archive = joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(archive, st; rng_seed = 0)
        @test load_archive(archive).meta.backend == "CUDA"
        step!(serial, hosts, dt; NB)
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
            fresh = make([population(n, L, k, k) for k in eachindex(hosts)])
            restore!(fresh, path)
            @test isequal(saved, cuda_hybrid_host_snapshot(fresh))
            compare(step!(fresh))
        end
        serialize(raw, (; saved..., time = T(2)^50))
        @test_throws "invalid Cartesian hybrid half-step phase" load_checkpoint!(st, raw)
        @test isequal(saved, cuda_hybrid_host_snapshot(st))
        if closure isa PolytropicElectrons
            pressure = saved.configuration.pressure
            if polytropic_power === :scaled
                for edited in (
                    (; pressure..., gamma = nextfloat(pressure.gamma)),
                    (; pressure..., policy = :other),
                )
                    badconfig = (; saved.configuration..., pressure = edited)
                    serialize(raw, (; saved..., configuration = badconfig))
                    @test_throws ArgumentError load_checkpoint!(st, raw)
                    @test isequal(saved, cuda_hybrid_host_snapshot(st))
                end
            end
            changed = (; pressure..., n0 = nextfloat(pressure.n0))
            configuration = (; saved.configuration..., pressure = changed)
            for bad in ((; saved..., configuration), (; saved..., schema = 1))
                serialize(raw, bad)
                @test_throws ArgumentError load_checkpoint!(st, raw)
                @test isequal(saved, cuda_hybrid_host_snapshot(st))
            end
            bad = deepcopy(saved)
            bad.fields.pe[begin] = nextfloat(bad.fields.pe[begin])
            serialize(raw, bad)
            @test_throws ArgumentError load_checkpoint!(st, raw)
            @test isequal(saved, cuda_hybrid_host_snapshot(st))
        end
        if closure isa CGLElectrons
            for key in (:B, :n, :ui, :magnitude, :parallel, :force, :alias)
                bad = deepcopy(saved)
                g = bad.gyrotropic
                r = g.opening
                if key === :alias
                    bad = (; bad..., gyrotropic = (; g..., opening = (; r..., n = bad.fields.n)))
                else
                    a =
                        key === :B ? r.B[2] :
                        key === :n ? r.n :
                        key === :ui ? r.ui[2] :
                        key === :force ? bad.fields.gradp[3] : getproperty(g.fields, key)
                    a[1] += T(1 / 8)
                end
                serialize(raw, bad)
                @test_throws ArgumentError load_checkpoint!(st, raw)
                @test isequal(saved, cuda_hybrid_host_snapshot(st))
            end
        end
        if live && !(closure isa EvolvingElectrons)
            c = saved.configuration.adiabatic
            for damaged in (
                (; c..., parallel = nextfloat(c.parallel)),
                (; c..., perpendicular = nextfloat(c.perpendicular)),
            )
                serialize(
                    raw,
                    (; saved..., configuration = (; saved.configuration..., adiabatic = damaged)),
                )
                @test_throws ArgumentError load_checkpoint!(st, raw)
                @test isequal(saved, cuda_hybrid_host_snapshot(st))
            end
        end
        if live
            for key in (:endpoint, :pressure, :B, :n, :ui, :alias)
                bad = deepcopy(saved)
                r = bad.opening
                if key == :alias
                    bad = (; bad..., opening = (; r..., pe = bad.fields.pe))
                else
                    a =
                        key == :endpoint ? bad.fields.pe :
                        key == :pressure ? r.pe : key == :B ? r.B[2] : key == :n ? r.n : r.ui[1]
                    a[1] += T(1 / 8)
                end
                serialize(raw, bad)
                @test_throws ArgumentError load_checkpoint!(st, raw)
                @test isequal(saved, cuda_hybrid_host_snapshot(st))
            end
        end
        if dissipative
            @test report.ohm_dissipation.eta == η
            @test report.ohm_dissipation.etaH == ηH
            @test saved.last_dissipation.inverse_density > 0
            invalid = (; saved.last_dissipation..., field = floatmax(Float64))
            for r in (nothing, invalid)
                serialize(raw, (; saved..., last_dissipation = r))
                @test_throws ArgumentError load_checkpoint!(st, raw)
                @test isequal(saved, cuda_hybrid_host_snapshot(st))
            end
        end
        if mixture
            for key in (:share, :slip, :force, :empty)
                bad = deepcopy(saved)
                r = bad.friction
                a =
                    key == :share ? r.parts[1] :
                    key == :slip ? r.slips[1][2] : key == :force ? r.field[3] : r.slips[3][1]
                a[1] += one(T)
                serialize(raw, bad)
                @test_throws ArgumentError load_checkpoint!(st, raw)
                @test isequal(saved, cuda_hybrid_host_snapshot(st))
            end
            @test all(a -> all(iszero, a), saved.friction.slips[3])
        end
        wrong = deepcopy(saved)
        wrong.fields.E[3][end] += one(T)
        serialize(raw, wrong)
        @test_throws ArgumentError load_checkpoint!(st, raw)
        @test isequal(saved, cuda_hybrid_host_snapshot(st))
        wrong = deepcopy(saved)
        wrong.species[1].weight[1] += one(T)
        serialize(raw, wrong)
        message = mixture ? "checkpoint species friction replay" : "checkpoint density replay"
        @test_throws message load_checkpoint!(st, raw)
        @test isequal(saved, cuda_hybrid_host_snapshot(st))
        unchanged = read(archive)
        copyto!(st.species[1].weight, wrong.species[1].weight)
        CUDA.synchronize()
        @test_throws message archive_run(archive, st)
        @test read(archive) == unchanged
        load_archive!(st, archive)
        @test isequal(saved, cuda_hybrid_host_snapshot(st))
    end
end

include("support/cuda_polytropic_power.jl")

@testset "Cartesian CGL predictor, force and history $n $T $shape" for (n, T, shape) in (
    ((9,), Float32, NGP()),
    ((8,), Float64, PCS()),
    ((6, 5), Float32, CIC()),
    ((5, 6), Float64, TSC()),
    ((4, 3, 5), Float32, TSC()),
    ((5, 6, 3), Float64, PCS()),
)
    closure = CGLElectrons(T(1 / 16), T(1 / 32), one(T), T(0.5))
    cartesian_case(n, T, shape; NB = 2, closure)
end

@testset "Atomic order before rounding the Cartesian density to Float32" begin
    # Adding the two smallest terms last gives exactly the half-ulp tie.
    # Adding them first puts the Float64 accumulator one ulp above it.
    n, T = (2, 2), Float32
    p = ParticleSet{2,T}(4prod(n))
    for (j, I) in enumerate(CartesianIndices(n))
        rows = (4j-3):4j
        for d = 1:2
            p.x[d][rows] .= I[d] - 1
        end
        p.weight[rows] .= (1, 2.0^-24, 2.0^-53, 2.0^-53)
        p.v[1][rows] .= (2.0^53, 2.0^24, -2.0^106, 0)
    end
    model = HybridModel(IsothermalElectrons(zero(T)))
    st = init!(cuda_hybrid_stepper(n, T.(n), model, resident(p); dt = T(1 / 128)))
    saved = cuda_hybrid_host_snapshot(st)
    in_directory() do dir
        raw = joinpath(dir, "raw")
        for (density, flux) in ((one(T), zero(T)), (nextfloat(one(T)), one(T)))
            fill!(saved.fields.n, density)
            fill!(saved.fields.ninv, inv(density))
            fill!(saved.fields.ui[1], flux / density)
            serialize(raw, saved)
            load_checkpoint!(st, raw)
            @test isequal(saved, cuda_hybrid_host_snapshot(st))
        end
    end
end

@testset "Cartesian CUDA hybrid $n $T $shape" for (n, T, shape) in (
    ((5, 4), Float32, PCS()),
    ((5, 4, 3), Float64, CIC()),
    ((8,), Float32, TSC()),
    ((5, 4), Float64, NGP()),
    ((4, 3, 2), Float32, TSC()),
    ((9,), Float64, PCS()),
    ((4, 3, 5), Float64, PCS()),
    ((8,), Float32, NGP()),
    ((5, 4), Float32, CIC()),
)
    cartesian_case(n, T, shape; NB = shape isa PCS ? 2 : 1)
end

@testset "Cartesian quadratic pressure $n $T $shape" for (n, T, shape) in (
    ((8,), Float32, TSC()),
    ((5, 4), Float32, PCS()),
    ((5, 4, 3), Float64, CIC()),
    ((4, 3, 2), Float32, TSC()),
    ((9,), Float64, PCS()),
    ((5, 4), Float64, NGP()),
)
    closure = PolytropicElectrons(T(3 / 32), T(5 / 4), T(2))
    cartesian_case(n, T, shape; NB = 2, closure)
end

@testset "Pressure range and rollback $T" for T in (Float32, Float64)
    n, L = (4, 2), (T(4), T(2))
    ps = ParticleSet{2,T}(8)
    ps.weight .= one(T)
    for (j, I) in enumerate(CartesianIndices(n)), d = 1:2
        ps.x[d][j] = I[d] - 1
    end
    function make(pe0, n0, γ = T(2))
        model = HybridModel(PolytropicElectrons(pe0, n0, γ))
        return cuda_hybrid_stepper(n, L, model, resident(ps); dt = T(1 / 16), shape = CIC())
    end
    @test_throws ArgumentError make(one(T), one(T), nextfloat(T(2)))
    shift = T === Float32 ? 80 : 600
    for sign in (-1, 1)
        # Squaring the ratio first loses range in the working precision.
        scale = ldexp(one(T), sign * shift)
        st = init!(make(scale, scale))
        s = cuda_hybrid_host_snapshot(st)
        @test all(==(inv(scale)), s.fields.pe)
        @test all(iszero, s.fields.gradp[1])
        @test_throws ArgumentError init!(make(one(T), scale))
    end
    st = init!(make(floatmin(T), one(T)))
    before = cuda_hybrid_host_snapshot(st)
    fill!(st.species[1].weight, T(1 / 2))
    @test_throws ArgumentError step!(st)
    fill!(st.species[1].weight, one(T))
    @test isequal(before, cuda_hybrid_host_snapshot(st))
end

@testset "A single Fourier mode per curl component $T" for T in (Float32, Float64)
    n = (5, 4, 3)
    L = T.((5, 8, 3))
    ps = ParticleSet{3,T}(prod(n))
    ps.weight .= T(2)
    for (j, I) in enumerate(CartesianIndices(n)), d = 1:3
        ps.x[d][j] = (I[d] - 1) * L[d] / n[d]
    end
    B = ntuple(3) do c
        d = mod1(c + 1, 3)
        [T(sinpi(2 * (I[d] - 1) / n[d])) for I in CartesianIndices(n)]
    end
    # B = (sin ky y, sin kz z, sin kx x). Curl has three negative cosines.
    expected = ntuple(3) do c
        d = mod1(c + 2, 3)
        [T(-2pi / L[d] * cospi(2 * (I[d] - 1) / n[d])) for I in CartesianIndices(n)]
    end
    model = HybridModel(IsothermalElectrons(T(1 / 16)))
    make(p) = cuda_hybrid_stepper(n, L, model, p; dt = T(1 / 128), B = map(resident, B))
    ions = resident(ps)
    ctx, stream = CUDA.context(), CUDA.stream()
    st = init!(make(ions))
    s = cuda_hybrid_host_snapshot(st)
    @test all(isone, s.fields.n)
    @test all(a -> maximum(abs, a) <= 32eps(T), s.fields.gradp)
    for c = 1:3
        a, b = mod1(c + 1, 3), mod1(c + 2, 3)
        @test maximum(abs, s.fields.J[c] - expected[c]) <= 32eps(T)
        @test maximum(abs, s.fields.E[c] - (expected[a] .* B[b] .- expected[b] .* B[a])) <= 64eps(T)
    end
    @test cuda_hybrid_host_diagnostics(st).divergence_max <= 32eps(T)
    # A valid first batch can be followed by a rejected stage with no publication.
    @test_throws ArgumentError step!(st; dt = T(1e18))
    @test isequal(cuda_hybrid_host_snapshot(st), s)
    @test CUDA.context() == ctx && CUDA.stream() == stream
    saved = ions.x
    ions.x = (saved[1], saved[1], saved[3])
    @test_throws ArgumentError init!(st)
    ions.x = saved
    @test isequal(cuda_hybrid_host_snapshot(st), s)
    @test step!(st) === st
end

@testset "Uniform drift through a periodic seam $count" for count in (255, 256, 257)
    T = Float32
    n = (5, 3)
    L = T.(n)
    ps = ParticleSet{2,T}(count)
    for i = 1:count
        ps.x[1][i] = i == 1 ? prevfloat(L[1]) : mod(i - 1, n[1]) + T(1 / 4)
        ps.x[2][i] = mod(div(i - 1, n[1]), n[2]) + T(1 / 4)
    end
    ps.v[1] .= T(1 / 4)
    ps.v[2] .= T(-1 / 8)
    ps.v[3] .= T(1 / 2)
    model = HybridModel(IsothermalElectrons(zero(T)))
    h = T(1 / 8)
    st = cuda_hybrid_stepper(
        n,
        L,
        model,
        [resident(ps), resident(ParticleSet{2,T}(0))];
        dt = h,
        shape = NGP(),
    )
    s = cuda_hybrid_host_snapshot(step!(init!(st)))
    @test sum(s.fields.n) == count
    @test all(a -> all(iszero, a), s.fields.E)
    @test s.species[1].v == ps.v
    for d = 1:2
        @test s.species[1].x[d] == mod.(ps.x[d] .+ h .* ps.v[d], L[d])
    end
end

# Two cold beams at each node have zero total current. With Bx = 1 each
# follows a unit-frequency gyro orbit. Compare to physical time t - h/2,
# without using the serial integrator or a discrete dispersion formula.
function gyro_error(T, h)
    n = (8,)
    p = ParticleSet{1,T}(16)
    for i = 1:16
        p.x[1][i] = mod(i - 1, 8)
        p.v[2][i] = i > 8 ? -one(T) : one(T)
        p.weight[i] = T(1 / 2)
    end
    B = map(resident, (ones(T, 8), zeros(T, 8), zeros(T, 8)))
    model = HybridModel(IsothermalElectrons(zero(T)))
    st = init!(cuda_hybrid_stepper(n, T.(n), model, resident(p); B, dt = h, shape = NGP()))
    for _ = 1:Int(1 / h)
        step!(st)
    end
    s = cuda_hybrid_host_snapshot(st)
    @test s.time == one(T)
    @test all(a -> all(iszero, a), s.fields.E)
    @test s.species[1].x == p.x
    t = 1.0 - h / 2
    _, y, z = s.species[1].v
    return maximum(hypot.(y .- p.v[2] .* cos(t), z .+ p.v[2] .* sin(t)))
end

@testset "Counterstream gyro phase $T" for T in (Float32, Float64)
    errors = map(h -> gyro_error(T, h), T.((1 / 4, 1 / 8, 1 / 16)))
    rates = log2.((errors[1] / errors[2], errors[2] / errors[3]))
    @info "Counterstream gyro error at carried half time" T errors rates
    @test all(r -> 1.85 < r < 2.15, rates)
    @test last(errors) < 0.001
end

@testset "Cartesian dissipative pressure $n $T $shape" for (n, T, shape, η, ηH) in (
    ((8,), Float32, TSC(), 1 / 64, 0.0),
    ((5, 4), Float32, PCS(), 1 / 64, 1 / 256),
    ((5, 4, 3), Float64, CIC(), 0.0, 1 / 256),
    ((4, 3, 2), Float32, TSC(), 0.0, 1 / 256),
    ((9,), Float64, PCS(), 1 / 64, 1 / 256),
    ((5, 4), Float64, NGP(), 1 / 64, 0.0),
)
    closure =
        iszero(ηH) ? IsothermalElectrons(T(1 / 16)) : PolytropicElectrons(T(3 / 32), T(5 / 4), T(2))
    cartesian_case(n, T, shape; NB = 2, closure, η, ηH)
end

@testset "Full Laplacian, ion recoil and magnetic stability $T" for T in (Float32, Float64)
    n = (4, 8)
    ps = ParticleSet{2,T}(prod(n))
    for (j, I) in enumerate(CartesianIndices(n)), d = 1:2
        ps.x[d][j] = I[d] - 1
    end
    η, ηH, h = 1 / 8, 1 / 64, T(1 / 16)
    k = π / 4
    g = HybridModel(IsothermalElectrons(zero(T)); η, ηH)
    make(B; model = g, dt = h, p = resident(ps)) =
        cuda_hybrid_stepper(n, T.(n), model, p; B = map(resident, B), dt)
    z = zeros(T, n)
    sy = [T(sinpi((I[2] - 1) / 4)) for I in CartesianIndices(n)]
    cy = [T(cospi((I[2] - 1) / 4)) for I in CartesianIndices(n)]
    ny = [T((-1)^(I[1] - 1)) for I in CartesianIndices(n)]
    tol = 128eps(T)
    # The Nyquist in x vanishes under the curl but contributes π² to
    # the Laplacian acting on Jx. J × B cannot contribute to Ex here.
    s = cuda_hybrid_host_snapshot(init!(make((z, z, ny .* sy))))
    @test maximum(abs, s.fields.J[1] .- k .* ny .* cy) < tol
    @test maximum(abs, s.fields.J[2]) < tol
    @test maximum(abs, s.fields.E[1] .- (η + ηH * (k^2 + π^2)) * k .* ny .* cy) < tol
    @test_throws ArgumentError make((z, z, sy); p = [resident(ps), resident(ps)])
    @test_throws ArgumentError make((z, z, sy); dt = T(16))
    # B=(sin ky,0,cos ky) has J=-kB. The only nonzero E is
    # resistive. Removing the full ion recoil leaves the markers at rest.
    st = init!(make((sy, z, cy)))
    rate = k^2 * (η + ηH * k^2)
    for j = 1:4
        step!(st)
        r = cuda_hybrid_host_snapshot(st)
        for c in (1, 3)
            expected = exp(-rate * h * j) .* (c == 1 ? sy : cy)
            @test maximum(abs, r.fields.B[c] .- expected) < 1e-11 + tol
        end
        @test maximum(a -> maximum(abs, a), only(r.species).v) < tol
    end
    saved = cuda_hybrid_host_snapshot(st)
    @test_throws ArgumentError step!(st; dt = T(1))
    @test isequal(saved, cuda_hybrid_host_snapshot(st))
    # Pure Ohmic diffusion with B parallel to x can also fail from
    # the mixed Hall bound after the particle trial was constructed.
    mixed = init!(
        make(
            (fill(T(64), n), z, z);
            model = HybridModel(IsothermalElectrons(zero(T)); η = 1 / 128),
        ),
    )
    saved = cuda_hybrid_host_snapshot(mixed)
    @test_throws "mixed RK4" step!(mixed)
    @test isequal(saved, cuda_hybrid_host_snapshot(mixed))
end

@testset "Resistive ion mixtures $n $T $shape" for (n, T, shape, quadratic) in (
    ((8,), Float32, TSC(), true),
    ((9,), Float64, PCS(), false),
    ((4, 3), Float32, PCS(), false),
    ((5, 4), Float64, CIC(), true),
    ((4, 3, 2), Float32, CIC(), true),
    ((5, 4, 3), Float64, NGP(), false),
)
    closure =
        quadratic ? PolytropicElectrons(T(3 / 32), T(5 / 4), T(2)) : IsothermalElectrons(T(1 / 16))
    cartesian_case(n, T, shape; NB = 2, closure, η = 1 / 64, ηH = 1 / 1024, mixture = true)
end

@testset "Separate electron recoil and charge-weighted drag $T" for T in (Float32, Float64)
    n, L = (4, 4), (T(4), T(4))
    function beam(q, m, v)
        ps = ParticleSet{2,T}(prod(n); q = T(q), m = T(m))
        fill!(ps.weight, T(1 / q))
        for (j, I) in enumerate(CartesianIndices(n)), d = 1:2
            ps.x[d][j] = I[d] - 1
        end
        fill!(ps.v[3], T(v))
        return resident(ps)
    end
    ions = [beam(1, 1, 1 / 4), beam(2, 4, -1 / 4)]
    h, eta = T(1 / 16), T(1 / 32)
    model = HybridModel(IsothermalElectrons(zero(T)); η = eta)
    build(p, law, mode) = cuda_hybrid_stepper(n, L, law, p; dt = h, species_drag = mode)
    @test_throws ArgumentError build(ions, model, nothing)
    @test_throws ArgumentError build(ions, model, :uncoupled)
    @test_throws ArgumentError build(ions[1:1], model, :charge_weighted)
    @test_throws ArgumentError build(ions, HybridModel(model.closure), :charge_weighted)
    st = init!(build(ions, model, :charge_weighted))
    # Equal charge densities give n=2, u=0, shares 2/3 and 4/3. The
    # friction in Ohm is -1/6. The separate ion accelerations are
    # -eta/2 and eta/4. The initial half kick conserves weighted momentum.
    saved = cuda_hybrid_host_snapshot(st)
    tol = 8eps(T)
    near(a, b) = maximum(abs, a .- b) <= tol
    for (part, slip, expected) in zip(saved.friction.parts, saved.friction.slips, (2 / 3, 4 / 3))
        @test near(part, expected)
        @test near(slip[3], expected == 2 / 3 ? 1 / 3 : -2 / 3)
    end
    @test near(saved.fields.E[3], -eta / 6)
    @test near(saved.friction.field[3], -1 / 6)
    a, b = cuda_hybrid_host_snapshot(step!(st)).species
    @test near(a.v[3], 1 / 4 - h * eta / 4)
    @test near(b.v[3], -1 / 4 + h * eta / 8)
    @test near(a.v[3] + 2b.v[3], -1 / 4)
end

@testset "A lost intermediate cannot erase species drag $T" for (T, a, b, d) in (
    (Float32, 64, 40, 120),
    (Float64, 430, 300, 800),
)
    n, L = (2, 2), (T(2), T(2))
    density = ldexp(one(T), a)
    q = ldexp(one(T), -b)
    speed = ldexp(one(T), -d)
    eta = ldexp(one(T), b + d - a)
    function stream(charge, u)
        p = ParticleSet{2,T}(4; q = charge, m = charge)
        for (i, I) in enumerate(CartesianIndices(n)), d = 1:2
            p.x[d][i] = I[d] - 1
        end
        fill!(p.weight, density / charge)
        fill!(p.v[3], u)
        return p
    end
    ions = [stream(q, speed), stream(2q, -speed), stream(one(T), zero(T))]
    # Each species contributes the same charge density. Bulk velocity
    # and current vanish. The full field rounds to -3, although a share
    # times the relative velocity rounds to zero before rescaling.
    model = HybridModel(IsothermalElectrons(zero(T)); η = eta)
    cpu = HybridStepper(FourierGrid(n, L), model, NGP(), 0)
    init!(cpu, ions)
    @test all(==(-T(3)), cpu.fields.E[3])
    st = cuda_hybrid_stepper(
        n,
        L,
        model,
        map(resident, ions);
        shape = NGP(),
        dt = inv(eta) / 64,
        species_drag = :charge_weighted,
    )
    @test_throws "Cartesian species friction rejected category 5" init!(st)

    # A separate route enters through the current in the ion force.
    cudaext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
    scalar(x) = resident(T[x])
    v(x) = (scalar(x), scalar(0), scalar(0))
    status = resident(zeros(Int64, 3))
    CUDA.@cuda threads = 1 blocks = 1 cudaext._ch_remove_resistance!(
        status,
        v(0),
        v(0),
        v(speed),
        eta,
        zero(T),
        nothing,
        scalar(q),
        v(0),
        1,
    )
    @test Array(status) == [6, 1, 1]
end

@testset "Evolving scalar pressure $n $T $shape" for (n, T, shape) in (
    ((8,), Float32, CIC()),
    ((9,), Float64, TSC()),
    ((6, 5), Float64, PCS()),
    ((5, 4), Float32, TSC()),
    ((5, 4, 3), Float64, NGP()),
    ((4, 3, 2), Float32, CIC()),
)
    cartesian_case(n, T, shape; NB = 2, closure = EvolvingElectrons(T(5 / 3)))
end

@testset "Adiabatic pressure rollback and cold limit $T" for T in (Float32, Float64)
    n = (8, 4)
    rows = ParticleSet{2,T}(prod(n); q = 1, m = 1)
    fill!(rows.weight, one(T))
    for (i, I) in enumerate(CartesianIndices(n))
        rows.x[1][i] = I[1] - 1
        rows.x[2][i] = I[2] - 1
        rows.v[1][i] = T(sinpi((I[1] - 1) / 4))
    end
    p = resident(ones(T, n))
    model = HybridModel(EvolvingElectrons(T(8)))
    make(; kwargs...) = cuda_hybrid_stepper(
        n,
        T.(n),
        model,
        resident(rows);
        dt = T(3 / 4),
        shape = NGP(),
        kwargs...,
    )
    @test_throws ArgumentError make(pe = ones(T, n))
    @test_throws ArgumentError make(pe = resident(fill(-one(T), n)))
    @test_throws ArgumentError make(pe = p, B = (p, resident(zeros(T, n)), resident(zeros(T, n))))
    @test_throws ArgumentError make(pe = p, heat_operator = :spectral)
    cold = init!(make())
    @test all(iszero, cuda_hybrid_host_snapshot(step!(cold; dt = T(1 / 64))).fields.pe)
    st = init!(make(pe = p))
    start = cuda_hybrid_host_snapshot(st)
    @test start.fields.pe == ones(T, n)
    # The midpoint markers remain in their original NGP cells.
    # div u = π/4 at x=0 sends the first pressure trial below zero.
    @test_throws "pressure trial" step!(st)
    @test isequal(start, cuda_hybrid_host_snapshot(st))
    @test step!(st; dt = T(1 / 64)) === st
    @test minimum(cuda_hybrid_host_snapshot(st).fields.pe) > 0
end

# A controlled magnetic subcycle. With uniform n and constant u, B=0
# remains zero since curl grad p vanishes. At fixed ion moments a wave of
# electron pressure translates by u*h. Exercise the non-axial derivatives.
@testset "Adiabatic pressure translation $n $T" for (n, T) in
                                                    (((4, 8), Float32), ((4, 4, 8), Float64))
    D = length(n)
    grid = CartesianIndices(n)
    ion = ParticleSet{D,T}(prod(n); q = 1, m = 1)
    fill!(ion.weight, one(T))
    for (j, I) in enumerate(grid), d = 1:D
        ion.x[d][j] = I[d] - 1
    end
    fill!(ion.v[D], one(T))
    wave(h) = [T(1 + sinpi((I[D] - 1 - h) / 4) / 4) for I in grid]
    cudaext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
    function error_at(NB)
        model = HybridModel(EvolvingElectrons(T(5 / 3)))
        st = init!(
            cuda_hybrid_stepper(
                n,
                T.(n),
                model,
                resident(ion);
                dt = one(T),
                NB,
                shape = NGP(),
                pe = resident(wave(0)),
            ),
        )
        final = cudaext._ch_scope(st) do
            f = st.candidate
            cudaext._cx_evolve_pressure!(st, f.B, f.pe, st.fields.opening, one(T))
            @test all(a -> maximum(abs, Array(a)) <= 32eps(T), f.B)
            return Array(f.pe)
        end
        @test abs(sum(Float64, final) - prod(n)) <= 8prod(n) * eps(T)
        return maximum(abs, final - wave(1))
    end
    errors = map(error_at, (1, 2, 4))
    @test errors[3] < 4e-6
    @test all(k -> 3.7 < log2(errors[k] / errors[k+1]) < 4.3, 1:2)
    @test maximum(abs, wave(-1) - wave(1)) > 0.3
    @test maximum(abs, wave(0) - wave(1)) > 0.15
end

@testset "A lost Fourier slope cannot freeze advection $T" for (T, domain, amplitude) in (
    (Float32, 48, -115),
    (Float64, 100, -1000),
)
    L = ldexp(one(T), domain)
    p0 = ldexp(one(T), amplitude)
    p = T[4, 5, 4, 3] .* p0
    dx = L / 4
    ion = ParticleSet{1,T}(4)
    ion.x[1] .= T.(0:3) .* dx
    fill!(ion.weight, dx)
    fill!(ion.v[1], dx)
    model = HybridModel(EvolvingElectrons(T(5 / 3)))
    h = T(1 / 8)
    g = FourierGrid((4,), (L,))
    # The mode underflows in the derivative, while velocity times the
    # derivative is a normal pressure rate of magnitude π*p0/2.
    @test iszero(2p0 * g.kvec[1][2])
    reference = HybridStepper(g, model, NGP(), 4)
    copyto!(reference.fields.pe, p)
    particles = deepcopy(ion)
    init!(reference, particles)
    step!(reference, particles, h; NB = 1)
    @test reference.fields.pe[1] / p0 ≈ T(4 - π / 16 + (π / 16)^3 / 6) rtol = 8eps(T)
    st = cuda_hybrid_stepper(
        (4,),
        (L,),
        model,
        resident(ion);
        dt = h,
        shape = NGP(),
        pe = resident(p),
    )
    @test_throws "Cartesian derivative rejected category 8" init!(st)
    @test !st.initialized
    if T === Float64
        # The specialized isothermal gradient uses the same safeguard.
        ion.weight .= dx .* T[4, 5, 4, 3]
        fill!(ion.v[1], zero(T))
        ideal = HybridModel(IsothermalElectrons(p0))
        fixed = cuda_hybrid_stepper((4,), (L,), ideal, resident(ion); dt = h, shape = CIC())
        @test_throws "Fourier gradient rejected category 8" init!(fixed)
    end
end

@testset "Unprimed velocity is a checkpoint source $n $T $shape" for (n, T, shape) in (
    ((4,), Float64, CIC()),
    ((4,), Float64, TSC()),
    ((4, 3), Float32, PCS()),
    ((3, 2, 3), Float64, NGP()),
)
    function ion(q)
        ps = ParticleSet{length(n),T}(prod(n); q = T(q), m = T(q))
        fill!(ps.weight, inv(T(q)))
        for (i, I) in enumerate(CartesianIndices(n)), d in eachindex(n)
            ps.x[d][i] = I[d] - 1
        end
        return resident(ps)
    end
    for mixed in (false, true)
        particles = mixed ? [ion(1), ion(2)] : [ion(1)]
        option = mixed ? (; species_drag = :charge_weighted) : (;)
        model = HybridModel(IsothermalElectrons(zero(T)); η = mixed ? 1 / 32 : 0)
        B = map(resident, (ones(T, n), zeros(T, n), zeros(T, n)))
        st = init!(
            cuda_hybrid_stepper(n, T.(n), model, particles; B, shape, dt = T(1 / 64), option...),
        )
        saved = cuda_hybrid_host_snapshot(st)
        in_directory() do dir
            raw = joinpath(dir, "state")
            archive = joinpath(dir, "archive")
            save_checkpoint(raw, st)
            archive_run(archive, st; rng_seed = 0)
            load_checkpoint!(st, raw)
            @test isequal(saved, cuda_hybrid_host_snapshot(st))
            # The mixed edit preserves total charge AND total flux. Its
            # individual slips, and hence the ion forces, are inconsistent.
            stale = deepcopy(saved)
            fill!(stale.species[1].v[2], one(T))
            mixed && fill!(stale.species[2].v[2], -one(T))
            serialize(raw, stale)
            @test_throws "checkpoint initial velocity replay" load_checkpoint!(st, raw)
            @test isequal(saved, cuda_hybrid_host_snapshot(st))
            old = read(archive)
            for (a, b) in zip(st.species, stale.species)
                copyto!(a.v[2], b.v[2])
            end
            CUDA.synchronize()
            @test_throws "checkpoint initial velocity replay" archive_run(archive, st)
            @test read(archive) == old
            load_archive!(st, archive)
            @test isequal(saved, cuda_hybrid_host_snapshot(st))
        end
    end
end

@testset "Replay checks the final flux normalization $n $T" for (n, T) in (
        ((4,), Float64),
        ((4, 2), Float32),
        ((4, 2, 2), Float64),
    ),
    cyclic in (false, true)

    # A stationary ion at each node supplies the entire rounded density.
    # Unit-weight tracers at the origin carry a normal signed flux. Only
    # the final multiplication by the inverse density can lose that flux.
    e = T === Float32 ? 100 : 600
    density = ldexp(one(T), e)
    lost = inv(density)
    edge = ldexp(floatmin(T), e)
    constructor = cyclic ? cuda_camcl_stepper : cuda_hybrid_stepper
    snapshot = cyclic ? cuda_camcl_host_snapshot : cuda_hybrid_host_snapshot
    core(s) = cyclic ? s.core : s
    function prepare(left, right)
        ps = ParticleSet{length(n),T}(prod(n) + 2; q = one(T), m = one(T))
        for (j, I) in enumerate(CartesianIndices(n)), d in eachindex(n)
            ps.x[d][j] = I[d] - 1
        end
        fill!(ps.weight, density)
        ps.weight[end-1:end] .= one(T)
        ps.v[3][end-1:end] .= (left, right)
        model = HybridModel(IsothermalElectrons(zero(T)))
        return constructor(n, T.(n), model, resident(ps); dt = T(1 / 32), NB = 2)
    end
    @test iszero(lost / density)
    s = init!(prepare(lost, -lost))
    saved = snapshot(s)
    @test all(==(density), core(saved).fields.n)
    @test all(iszero, core(saved).fields.ui[3])
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
        save_checkpoint(raw, s)
        archive_run(arc, s; rng_seed = 0)
        previous = read(arc)
        reader = load_checkpoint!(prepare(zero(T), zero(T)), raw)
        @test isequal(snapshot(reader), saved)
        for sign in (-one(T), one(T))
            @test_throws "category 5" init!(prepare(sign * lost, zero(T)))
            bad = deepcopy(saved)
            v = only(core(bad).species).v[3]
            v[end-1:end] .= (sign * lost, zero(T))
            serialize(raw, bad)
            @test_throws "initial velocity replay" load_checkpoint!(reader, raw)
            @test isequal(snapshot(reader), saved)
            copyto!(only(s.species).v[3], v)
            CUDA.synchronize()
            @test_throws "initial velocity replay" archive_run(arc, s; rng_seed = 0)
            @test read(arc) == previous
            load_archive!(s, arc)
            @test isequal(snapshot(s), saved)
            valid = init!(prepare(sign * edge, zero(T)))
            original = snapshot(valid)
            @test core(original).fields.ui[3][1] == sign * floatmin(T)
            save_checkpoint(raw, valid)
            load_checkpoint!(reader, raw)
            @test isequal(snapshot(reader), original)
            load_archive!(reader, arc)
        end
    end
end

@testset "Unprimed cancelling flux can exceed the unsigned Float64 range" begin
    q = floatmin(Float64)
    ion = ParticleSet{1,Float64}(8; q, m = q)
    ion.x[1] .= repeat(0:3; inner = 2)
    ion.weight .= inv(q)
    ion.v[2] .= repeat([2.0, -2.0], 4)
    model = HybridModel(IsothermalElectrons(0.0))
    st = init!(cuda_hybrid_stepper((4,), (4.0,), model, resident(ion); dt = 1 / 64))
    saved = cuda_hybrid_host_snapshot(st)
    @test all(==(2.0), saved.fields.n)
    @test all(iszero, saved.fields.ui[2])
    in_directory() do dir
        raw = joinpath(dir, "unprimed")
        save_checkpoint(raw, st)
        load_checkpoint!(st, raw)
        @test isequal(saved, cuda_hybrid_host_snapshot(st))
    end
end

@testset "Cartesian spectral heat $n $T $shape" for (n, T, shape, tensor) in (
    ((5, 4), Float32, PCS(), true),
    ((4, 3, 5), Float64, CIC(), true),
    ((8,), Float64, TSC(), false),
    ((7,), Float32, NGP(), true),
    ((4, 5), Float64, TSC(), false),
    ((4, 3, 5), Float32, PCS(), false),
)
    closure =
        tensor ?
        FieldAlignedConductingElectrons(
            T(5 / 3);
            κ_parallel = T(1 / 8),
            κ_perpendicular = T(1 / 64),
        ) : ConductingElectrons(T(5 / 3); κ = T(1 / 16))
    cartesian_case(n, T, shape; NB = 2, closure)
end

# With constant field (1,1,1), n=1, ui=0 and curl grad p=0, only
# conduction acts. Axis 1 is Nyquist, the other waves have k=π/2.
# The Nyquist axis contributes K11 but has no cross terms with the
# vector of odd derivatives. Axes 2 and 3 have a nonzero cross term.
@testset "Independent mixed Nyquist heat $D $T" for (D, T) in ((2, Float32), (3, Float64))
    n = ntuple(_ -> 4, D)
    grid = CartesianIndices(n)
    # Keep the public oversized-step check inside the Boris angle
    # domain so it reaches the conduction test at the frozen moments.
    ion = ParticleSet{D,T}(prod(n); m = T(1024))
    fill!(ion.weight, one(T))
    for (j, I) in enumerate(grid), d = 1:D
        ion.x[d][j] = T(I[d] - 1)
    end
    b = ntuple(_ -> ones(T, n), 3)
    shape = NGP()
    phase(I) = I[1] - 1 + sum(I[d] - 1 for d = 2:D) / 2
    wave = [T(cospi(phase(I))) for I in grid]
    p = one(T) .+ wave ./ 4
    dt = T(3 / 4)
    k, r = T(1 / 8), T(1 / 32)
    closure = FieldAlignedConductingElectrons(T(2); κ_parallel = k, κ_perpendicular = r)
    make(NB, B = b, c = closure; operator = :spectral) = cuda_hybrid_stepper(
        n,
        T.(n),
        HybridModel(c),
        resident(ion);
        dt,
        NB,
        shape,
        pe = resident(p),
        B = map(resident, B),
        heat_operator = operator,
    )
    zeroB = ntuple(_ -> zeros(T, n), 3)
    @test_throws "nonzero magnetic direction" make(1, zeroB)
    @test_throws ArgumentError make(1; operator = :faces)
    equal = FieldAlignedConductingElectrons(T(2); κ_parallel = k, κ_perpendicular = k)
    @test cuda_hybrid_host_snapshot(init!(make(1, zeroB, equal))).fields.pe == p

    cu = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
    z = dt * π^2 * (r * (1 + (D - 1) / 4) + (k - r) * (1 + (D - 1)^2 / 4) / 3)
    exact = 1 .+ exp(-z) .* wave ./ 4
    rk(x) = 1 + x + x^2 / 2 + x^3 / 6 + x^4 / 24
    errors = map((1, 2, 4)) do NB
        st = init!(make(NB))
        before = cuda_hybrid_host_snapshot(st)
        result = cu._ch_scope(st) do
            f = st.candidate
            cu._cx_evolve_pressure!(st, f.B, f.pe, st.fields.opening, dt)
            @test all(a -> maximum(abs, Array(a) .- 1) <= 64eps(T), f.B)
            Array(f.pe)
        end
        @test abs(sum(Float64, result) - prod(n)) <= 8prod(n) * eps(T)
        @test maximum(abs, result .- (1 .+ rk(-z / NB)^NB .* wave ./ 4)) < 32eps(T)
        @test_throws "strict RK4 diffusion bound" step!(st; dt = T(2NB))
        @test isequal(before, cuda_hybrid_host_snapshot(st))
        maximum(abs, result - exact)
    end
    @test errors[3] < 4e-6
    @test log2(errors[1] / errors[2]) > 3.7
    @test log2(errors[2] / errors[3]) > 3.7
    @test maximum(abs, exact - p) > 0.08
end

@testset "Conductive temperature differences at grid precision $T" for T in (Float32, Float64)
    cu = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
    # Different temperatures with identical rounded p/n.
    p = T[1, 1+eps(T)]
    n = T[1+eps(T), 1+2eps(T)]
    @test p[1] / n[1] == p[2] / n[2]
    q = Rational{BigInt}
    exact = T(q(p[2]) / q(n[2]) - q(p[1]) / q(n[1]))
    @test exact > 0
    ion = ParticleSet{1,T}(2)
    ion.x[1] .= T[0, 1]
    fill!(ion.weight, one(T))
    c = ConductingElectrons(T(2); κ = T(1 / 8))
    st = init!(
        cuda_hybrid_stepper(
            (2,),
            (T(2),),
            HybridModel(c),
            resident(ion);
            dt = T(1 / 32),
            shape = NGP(),
            pe = resident(p),
        ),
    )
    cu._ch_scope(st) do
        h = st.work.adiabatic.rates[1]
        @test cu._cx_heat!(st, h, resident(p), resident(n), st.fields.B)
        expected = T(π^2 * exact / 16)
        @test isapprox(Array(h), T[expected, -expected]; rtol = 8eps(T), atol = 0)
        @test cu._cx_heat!(st, h, resident(2 .* n), resident(n), st.fields.B)
        @test all(iszero, Array(h))
    end
end

@testset "Cartesian harmonic heat $n $T $shape $policy" for (n, T, shape, policy) in (
    ((8,), Float64, TSC(), 10),
    ((4, 5), Float32, PCS(), 11),
    ((5, 4, 3), Float64, CIC(), 12),
    ((7,), Float32, NGP(), 13),
    ((5, 4, 3), Float32, CIC(), 10),
    ((5,), Float64, PCS(), 11),
    ((4, 5), Float32, TSC(), 12),
    ((4, 5, 3), Float64, NGP(), 13),
)
    common = (; electron_mass = T(1 / 2), alpha = T(1 / 16))
    closure = if policy in (10, 11)
        FluxLimitedConductingElectrons{T}(
            T(5 / 3);
            common...,
            kappa = T(1 / 8),
            conductivity = policy == 10 ? :constant : :spitzer,
            reference_temperature = T(1 / 4),
        )
    elseif policy == 12
        FieldAlignedFluxLimitedConductingElectrons{T}(
            T(5 / 3);
            common...,
            κ_parallel = T(1 / 8),
            κ_perpendicular = T(1 / 64),
        )
    else
        FieldAlignedSpitzerConductingElectrons{T}(
            T(5 / 3);
            common...,
            κ_parallel = T(1 / 8),
            κ_perpendicular = T(1 / 64),
            reference_temperature = T(1 / 4),
        )
    end
    cartesian_case(n, T, shape; NB = 2, closure)
end

# A fixed-density plasma with a tilted field, one ordinary wave and a
# Nyquist wave. Evaluate the D and N matrices from real trigonometric sums
# without FFTs. The y and z fluxes contribute to saturation even in D1.
@testset "Out-of-plane fluxes and a shared harmonic cap $T" for T in (Float32, Float64)
    cu = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
    n = 8
    h = T(1 / 8)
    ion = ParticleSet{1,T}(n; m = T(1024))
    ion.x[1] .= 0:(n-1)
    fill!(ion.weight, one(T))
    p = T[1 + cospi(2i / n) / 4 + (-1)^i / 16 for i = 0:n-1]
    b = map(x -> fill(T(x), n), (1, 2, 2))
    D = [-2sum((2π * j / n) * sinpi(2j * (i - k) / n) for j = 1:3) / n for i = 1:n, k = 1:n]
    N = [π * (-1)^(i - k) / n for i = 1:n, k = 1:n]
    function reference(a; transverse = true, nyquist = true, spitzer = true)
        ordinary = D * a
        even = N * a
        scale = spitzer ? a .^ 2.5 : ones(n)
        x = (1 / 2 + 8 / 16) / 9
        y = (1 / 2 - 1 / 16) * 2 / 9
        full = sqrt.((x^2 + 2transverse * y^2) .* ordinary .^ 2 .+ nyquist * x^2 .* even .^ 2)
        cap = a .^ 1.5 ./ 64
        gain = scale ./ (1 .+ scale .* full ./ cap)
        @test all(gain .* full .<= cap)
        return D * (x .* gain .* ordinary) - N * (x .* gain .* even)
    end
    closure = FieldAlignedSpitzerConductingElectrons{T}(
        2;
        κ_parallel = 1 / 2,
        κ_perpendicular = 1 / 16,
        reference_temperature = 1,
        electron_mass = 1,
        alpha = 1 / 64,
    )
    make(initial = p, law = closure, B = b) = cuda_hybrid_stepper(
        (n,),
        (T(n),),
        HybridModel(law),
        resident(ion);
        dt = h,
        shape = NGP(),
        pe = resident(initial),
        B = map(resident, B),
    )
    u = Float64.(p)
    k1 = reference(u)
    k2 = reference(u + (h / 2) * k1)
    k3 = reference(u + (h / 2) * k2)
    k4 = reference(u + h * k3)
    exact = u + (h / 6) * (k1 + 2k2 + 2k3 + k4)
    for wrong in (
        reference(u; transverse = false),
        reference(u; nyquist = false),
        reference(u; spitzer = false),
    )
        @test maximum(abs, k1 - wrong) > 1e-4
    end
    st = init!(make())
    before = cuda_hybrid_host_snapshot(st)
    cu._ch_scope(st) do
        rate = st.work.adiabatic.rates[1]
        density = resident(ones(T, n))
        @test cu._cx_heat!(st, rate, resident(p), density, st.fields.B)
        actual = Array(rate)
        @test maximum(abs, actual - k1) < 64eps(T)
        @test sum(actual ./ p) > 0
        @test abs(sum(actual)) < 8eps(T)
        @test_throws "projected conductive entropy" cu._cx_entropy(
            resident(-actual),
            resident(p),
            density,
            1.0,
        )
        f = st.candidate
        cu._cx_evolve_pressure!(st, f.B, f.pe, st.fields.opening, h)
        @test maximum(abs, Array(f.pe) - exact) < 64eps(T)
    end
    @test_throws "Spitzer heat exceeds" step!(st; dt = T(2))
    @test isequal(before, cuda_hybrid_host_snapshot(st))
    @test step!(st) === st
    cold = zeros(T, n)
    @test all(iszero, cuda_hybrid_host_snapshot(step!(init!(make(cold)))).fields.pe)
    mixed = copy(p)
    mixed[1] = zero(T)
    frozen = init!(make(mixed))
    start = cuda_hybrid_host_snapshot(frozen)
    @test_throws "requires positive temperature" step!(frozen)
    @test isequal(start, cuda_hybrid_host_snapshot(frozen))
    zeroB = map(zero, b)
    @test_throws "nonzero magnetic direction" make(cold, closure, zeroB)
    off = FieldAlignedFluxLimitedConductingElectrons{T}(2; κ_parallel = 0, electron_mass = 1)
    @test all(isfinite, cuda_hybrid_host_snapshot(step!(init!(make(mixed, off, zeroB)))).fields.pe)
end

# A cold state has no heat flux, but the anisotropic tensor still
# requires a direction at every stage. With ux = 1 the transverse field
# obeys ∂t By = −∂x By. The x force is only ±2^-64, so midpoint ux rounds
# to one. At dt = 2 the first trial is 2sin x, with two exact nulls.
@testset "Cold field-aligned heat at a magnetic null $T" for T in (Float32, Float64)
    n = (4, 2)
    L = (T(2π), T(2))
    ion = ParticleSet{2,T}(prod(n))
    for (i, I) in enumerate(CartesianIndices(n))
        ion.x[1][i] = (I[1] - 1) * (L[1] / 4)
        ion.x[2][i] = I[2] - 1
    end
    fill!(ion.weight, L[1] / 4)
    fill!(ion.v[1], one(T))
    by = repeat(T[1, 1, -1, -1], 1, 2) .* ldexp(one(T), -32)
    function make(closure)
        B = map(resident, (zeros(T, n), by, zeros(T, n)))
        return init!(
            cuda_hybrid_stepper(
                n,
                L,
                HybridModel(closure),
                resident(ion);
                dt = T(2),
                shape = NGP(),
                B,
            ),
        )
    end
    args = (; κ_parallel = T(1 / 32), electron_mass = 1, alpha = 1)
    for law in (
        FieldAlignedFluxLimitedConductingElectrons{T}(2; args...),
        FieldAlignedSpitzerConductingElectrons{T}(2; args..., reference_temperature = 1),
    )
        st = make(law)
        before = cuda_hybrid_host_snapshot(st)
        @test_throws "nonzero magnetic direction" step!(st)
        @test isequal(before, cuda_hybrid_host_snapshot(st))
        @test step!(st; dt = T(1 / 8)) === st
        @test all(iszero, cuda_hybrid_host_snapshot(st).fields.pe)
    end
    # A scalar conductivity admits the same cold magnetic trial.
    equal = FieldAlignedFluxLimitedConductingElectrons{T}(2; args..., κ_perpendicular = T(1 / 32))
    saved = cuda_hybrid_host_snapshot(step!(make(equal)))
    @test all(isone, saved.opening.ui[1])
    @test all(iszero, saved.fields.pe)
    @test all(!iszero, saved.fields.B[2])
end

# Diagonal and off-diagonal terms rounded separately can erase the
# entire weaker response. Supply the slopes directly to isolate this
# effect from the conditioning of the Fourier gradient.
@testset "Cartesian conductivity contrast $T" for T in (Float32, Float64)
    cu = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
    strong = T(2)^55
    # A term below even the spacing of a product residual can become
    # the entire dot product. Permuting the axes must keep that term.
    u, v, tiny = T(1 + 2.0^-26), T(1 + 2.0^-27), T(2)^-111
    for (b, g, axial, transverse) in (
        ((1, 1, 0), (1, -1, 0), strong, one(T)),
        ((3, 1, 5), (1, 2, -1), strong, one(T)),
        ((3, 1, 5), (1, nextfloat(T(2)), -1), strong, one(T)),
        ((3, 1, 5), (3, 1, 5), one(T), strong),
        ((3, 1, 5), (3, 1, nextfloat(T(5))), one(T), strong),
        ((u, 1, u), (v, tiny, -v), inv(tiny), one(T)),
        ((u, u, 1), (v, -v, tiny), inv(tiny), one(T)),
        # The two inner determinants of the transverse projection
        # have opposite leading terms. Keep the weak component through
        # the second cross product and the common harmonic cap.
        ((1, 1, 1), (tiny, 1, -1), zero(T), T(3)),
        ((1, 1, 1), (-1, -tiny, 1), one(T), T(3)),
        ((1, 1, 1), (1, -1, tiny), zero(T), T(3)),
        ((3, 5, 7), (1, 7strong, -5strong), zero(T), T(3)),
        # A component of the projected contrast can cancel the weak
        # isotropic response, in either ordering of the eigenvalues.
        ((1, 1, 1), (1, -2.5, tiny), T(3), one(T)),
        ((1, 1, 1), (tiny, 1, 5), one(T), T(2)),
        ((1, 1, 1), (-1, -T(3) / strong, 1), strong, one(T)),
    )
        a, x = BigFloat.(b), BigFloat.(g)
        projection = sum(a .* x) / sum(abs2, a)
        raw =
            @. BigFloat(transverse) * x + (BigFloat(axial) - BigFloat(transverse)) * a * projection
        limited = raw ./ (1 + sqrt(sum(abs2, raw)))
        volume(u) = resident(fill(T(u), 3, 3, 3))
        B, p = map(volume, b), volume(1)
        for capped in (false, true)
            status = resident(zeros(Int64, 3))
            slopes = map(u -> resident(fill(Complex{T}(u), 3, 3, 3)), g)
            if capped
                CUDA.@cuda threads = 32 cu._cx_limited_flux!(
                    status,
                    slopes,
                    B,
                    p,
                    p,
                    Float64(axial),
                    Float64(transverse),
                    1.0,
                    1.0,
                    false,
                    1.0,
                    one(T),
                    27,
                )
            else
                CUDA.@cuda threads = 32 cu._cx_tensor_flux!(
                    status,
                    slopes,
                    B,
                    axial,
                    transverse,
                    one(T),
                    27,
                )
            end
            @test iszero(Array(status))
            reference = T.(capped ? limited : raw)
            for d = 1:3
                @test all(z -> isapprox(z, reference[d]; rtol = 96eps(T)), Array(slopes[d]))
            end
        end
    end
end

@testset "One occupied ion species has exactly zero slip $n $T" for (n, T) in (
    ((4,), Float64),
    ((4, 4), Float32),
    ((4, 4), Float64),
)
    # At each node the flux is five and the density three. Dividing by
    # three and multiplying by its rounded inverse give different speeds.
    @test T(5) / T(3) != T(5) * inv(T(3))
    D = length(n)
    L = map(T, n)
    ions = ParticleSet{D,T}(2prod(n); q = one(T), m = one(T))
    for (p, I) in enumerate(CartesianIndices(n)), b = 1:2
        j = 2(p - 1) + b
        for d = 1:D
            ions.x[d][j] = I[d] - 1
        end
        ions.weight[j] = b
        ions.v[3][j] = b
    end
    empty = ParticleSet{D,T}(1; q = T(11), m = T(11))
    empty.weight[1] = 0
    law = HybridModel(IsothermalElectrons(zero(T)); η = T(1 / 16))
    build() = cuda_hybrid_stepper(
        n,
        L,
        law,
        [resident(ions), resident(empty)];
        dt = T(1 / 32),
        species_drag = :charge_weighted,
    )
    st = init!(build())
    function check(s)
        @test all(==(T(3)), s.fields.n)
        @test all(isone, s.friction.parts[1])
        @test all(a -> all(iszero, a), s.friction.field)
        @test all(a -> all(iszero, a), Iterators.flatten(s.friction.slips))
        @test all(a -> all(iszero, a), s.fields.E)
        @test s.species[1].v == ions.v
    end
    check(cuda_hybrid_host_snapshot(st))
    mktempdir() do dir
        file = joinpath(dir, "single")
        save_checkpoint(file, st)
        other = load_checkpoint!(build(), file)
        check(cuda_hybrid_host_snapshot(step!(other)))
        if T === Float32
            # The earlier writer used direct division for the species
            # and a rounded inverse for the bulk. Its entire first phase
            # is still valid. Combining the two rules in one grid is not.
            legacy = cuda_hybrid_host_snapshot(st)
            z = T(3) * (T(5) / T(3) - T(5) * inv(T(3)))
            for a in (legacy.friction.field[3], legacy.friction.slips[1][3])
                fill!(a, z)
            end
            fill!(legacy.fields.E[3], z / 16)
            serialize(file, legacy)
            reader = load_checkpoint!(build(), file)
            @test isequal(cuda_hybrid_host_snapshot(reader), legacy)
            altered = deepcopy(legacy)
            altered.fields.E[3][1] = 0
            altered.friction.slips[1][3][1] = 0
            altered.friction.field[3][1] = 0
            serialize(file, altered)
            @test_throws "initial velocity replay" load_checkpoint!(reader, file)
            @test isequal(cuda_hybrid_host_snapshot(reader), legacy)
        end
    end
end

@testset "Co-moving ion mixtures and resolved small drifts $n $T" for (n, T) in (
    ((4,), Float64),
    ((4, 4), Float32),
    ((4, 4), Float64),
)
    D = length(n)
    L = map(T, n)
    model = HybridModel(IsothermalElectrons(zero(T)); η = T(1 / 16))
    function build(kind)
        charges = kind === :midpoint ? [1, 2, 4] : kind === :reordered ? [2, 1] : [1, 2]
        ions = map(charges) do q
            ps = ParticleSet{D,T}(2prod(n); q = T(q), m = T(q))
            for (p, I) in enumerate(CartesianIndices(n)), b = 1:2
                j = 2(p - 1) + b
                for d = 1:D
                    ps.x[d][j] = I[d] - 1
                end
                if kind === :rounded_total
                    # Each flux/density is exactly 3/4. Rounding their
                    # sums independently destroys that identity.
                    density = q == 1 ? one(T) : T(1 / 2) + 2eps(T)
                    ps.weight[j] = b == 1 ? density / q : zero(T)
                    ps.v[3][j] = T(3 / 4)
                elseif kind in (:one_sided, :reordered)
                    # Γ rounds to 2. Both ions feel the relative drift.
                    ps.weight[j] = b == 1 ? one(T) / q : zero(T)
                    ps.v[3][j] = q == 1 ? one(T) : nextfloat(one(T))
                elseif kind === :midpoint
                    # The second flux is halfway between grid numbers.
                    # The third speed is close to the first, but more
                    # than four epsilons away from the completed mean.
                    ps.weight[j] = (q == 4 ? T(1 / 8) : one(T)) / (2q)
                    ps.v[3][j] =
                        q == 1 ? one(T) :
                        q == 2 ? one(T) - 4eps(T) + (b - 1) * eps(T) / 2 : one(T) + 4eps(T)
                else
                    # Each species has density 3 and flux 5. Perturb
                    # the two fluxes oppositely by a single spacing.
                    ps.weight[j] = T(b / q)
                    ps.v[3][j] = T(b)
                    if kind === :drift && b == 2
                        ps.v[3][j] += (q == 1 ? -1 : 1) * eps(T(5)) / 2
                    end
                end
            end
            return resident(ps)
        end
        cuda_hybrid_stepper(n, L, model, ions; dt = T(1 / 32), species_drag = :charge_weighted)
    end
    for kind in (:common, :rounded_total, :drift, :one_sided, :reordered, :midpoint)
        kind === :midpoint && T !== Float32 && continue
        st = init!(build(kind))
        s = cuda_hybrid_host_snapshot(st)
        if kind === :drift
            for (i, sign) in enumerate((-1, 1))
                expected = sign * 2 * (2i / 3) * eps(T(5))
                @test all(v -> isapprox(v, expected; rtol = 4eps(T)), s.friction.slips[i][3])
            end
        elseif kind in (:one_sided, :reordered)
            order = kind === :reordered ? (4, -2) : (-2, 4)
            for (i, k) in enumerate(order)
                @test all(v -> isapprox(v, k * eps(T) / 3; rtol = 4eps(T)), s.friction.slips[i][3])
            end
            @test all(v -> isapprox(v, eps(T) / 3; rtol = 4eps(T)), s.friction.field[3])
        elseif kind === :midpoint
            # n = 17/8, P = 7/2, n*v₃ - Γ = 12ε.
            @test all(v -> isapprox(v, 204eps(T) / 7; rtol = 4eps(T)), s.friction.slips[3][3])
        else
            @test all(a -> all(iszero, a), Iterators.flatten(s.friction.slips))
            @test all(a -> all(iszero, a), s.friction.field)
            @test all(a -> all(iszero, a), s.fields.E)
        end
        mktempdir() do dir
            file = joinpath(dir, "raw")
            save_checkpoint(file, st)
            reader = load_checkpoint!(build(kind), file)
            @test isequal(cuda_hybrid_host_snapshot(reader), s)
            next = cuda_hybrid_host_snapshot(step!(reader))
            function reject_zero(source, accepted)
                damaged = deepcopy(source)
                damaged.fields.E[3][1] = 0
                damaged.friction.field[3][1] = 0
                for r in damaged.friction.slips
                    r[3][1] = 0
                end
                serialize(file, damaged)
                @test_throws "initial velocity replay" load_checkpoint!(reader, file)
                @test isequal(cuda_hybrid_host_snapshot(reader), accepted)
            end
            if kind in (:common, :rounded_total)
                @test all(a -> all(iszero, a), next.fields.E)
            elseif T === Float32
                # A small physical slip cannot vanish at any node,
                # even if the combined force is changed to match.
                reject_zero(s, next)
            end
            if T === Float32 && kind === :common
                # The previous rule used 5/3 minus 10*inv(6). A complete
                # historical payload is valid, a mixture of rules is not.
                legacy = deepcopy(s)
                d = T(5) / T(3) - T(10) * inv(T(6))
                for i = 1:2
                    speed = T(2i / 3) * d
                    fill!(legacy.friction.slips[i][3], 6speed)
                    legacy.friction.field[3] .+= 3speed
                end
                legacy.fields.E[3] .= legacy.friction.field[3] ./ 16
                serialize(file, legacy)
                load_checkpoint!(reader, file)
                @test isequal(cuda_hybrid_host_snapshot(reader), legacy)
                reject_zero(legacy, legacy)
            end
        end
    end
end

@testset "Empty species still needs a normal share numerator $n $T" for (n, T) in (
    ((4,), Float64),
    ((4, 2), Float32),
    ((4, 2, 2), Float64),
)
    e = T === Float32 ? 40 : 400
    ratio = ldexp(one(T), -e)
    edge = ldexp(floatmin(T), e)
    # The exact numerator is 1.5 units of the subnormal spacing. Rounding
    # it to two units, then dividing, overstates the normal share by 1/3.
    tie = T(1.5) * ldexp(nextfloat(zero(T)), e)
    function build(density)
        main = ParticleSet{length(n),T}(prod(n))
        for (i, I) in enumerate(CartesianIndices(n)), d in eachindex(n)
            main.x[d][i] = I[d] - 1
        end
        fill!(main.weight, density)
        empty = ParticleSet{length(n),T}(0; q = ratio, m = ratio)
        law = HybridModel(IsothermalElectrons(zero(T)); η = 1 / 16, nfloor = tie / 8)
        return cuda_hybrid_stepper(
            n,
            T.(n),
            law,
            [resident(main), resident(empty)];
            dt = T(1 / 32),
            species_drag = :charge_weighted,
        )
    end
    st = init!(build(edge))
    snap = cuda_hybrid_host_snapshot
    saved = snap(st)
    @test all(==(ratio), saved.friction.parts[2])
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 0)
        previous = read(arc)
        reader = load_checkpoint!(build(edge), raw)
        @test isequal(snap(reader), saved)
        for density in (edge / 2, tie)
            numerator = ratio * density
            @test issubnormal(numerator)
            @test_throws "friction rejected category 5" init!(build(density))
            part = numerator / density
            @test density == tie ? part > T(1.3) * ratio : part == ratio
            bad = deepcopy(saved)
            for s in (st, bad)
                fill!(s.species[1].weight, density)
                fill!(s.fields.n, density)
                fill!(s.fields.ninv, inv(density))
                f = s === st ? st.fields.friction : bad.friction
                fill!(f.parts[2], part)
            end
            CUDA.synchronize()
            serialize(raw, bad)
            @test_throws "friction replay" load_checkpoint!(reader, raw)
            @test isequal(snap(reader), saved)
            @test_throws "friction replay" archive_run(arc, st; rng_seed = 0)
            @test read(arc) == previous
            load_archive!(st, arc)
            @test isequal(snap(st), saved)
        end
    end
end

@testset "A dominant population cannot hide a lost moment $n $T" for (n, T) in (
    ((4,), Float64),
    ((4, 4), Float32),
    ((4, 4), Float64),
)
    D = length(n)
    for mode in (:density, :flux, :negative_flux, :ratio)
        ratio = mode === :ratio
        flux = mode in (:flux, :negative_flux)
        model = HybridModel(IsothermalElectrons(zero(T)); η = ratio ? T(1 / 16) : zero(T))
        function build(tiny)
            main = ParticleSet{D,T}(prod(n); q = one(T), m = one(T))
            for (j, I) in enumerate(CartesianIndices(n)), d = 1:D
                main.x[d][j] = I[d] - 1
            end
            fill!(main.weight, one(T))
            q = ldexp(one(T), ratio ? -40 : -70)
            # Two inactive rows make the replay order bound nontrivial.
            tracer = ParticleSet{D,T}(3; q, m = one(T))
            fill!(tracer.weight, zero(T))
            if flux
                fill!(main.v[3], one(T))
                tracer.weight[1] = one(T)
                tracer.v[3][1] = tiny
            else
                tracer.weight[1] = tiny
            end
            cuda_hybrid_stepper(
                n,
                map(T, n),
                model,
                [resident(main), resident(tracer)];
                dt = T(1 / 32),
                species_drag = ratio ? :charge_weighted : nothing,
            )
        end
        # Exactly normal at the final product q*w, q*v or q²*w.
        # The Float64 order interval can straddle the normal boundary.
        good = ldexp(floatmin(T), ratio ? 80 : 70)
        mode === :negative_flux && (good = -good)
        invalid = good / 32
        @test_throws "category 5" init!(build(invalid))
        st = init!(build(good))
        mktempdir() do dir
            file = joinpath(dir, "raw")
            original = cuda_hybrid_host_snapshot(st)
            save_checkpoint(file, st)
            reader = load_checkpoint!(build(zero(T)), file)
            @test isequal(cuda_hybrid_host_snapshot(reader), original)
            damaged = deepcopy(original)
            tracer = damaged.species[2]
            (flux ? tracer.v[3] : tracer.weight)[1] = invalid
            serialize(file, damaged)
            @test_throws "replay" load_checkpoint!(reader, file)
            @test isequal(cuda_hybrid_host_snapshot(reader), original)
            live = st.species[2]
            fill!(flux ? live.v[3] : live.weight, invalid)
            target = joinpath(dir, "damaged")
            @test_throws "replay" save_checkpoint(target, st)
            @test !isfile(target)
        end
    end
end

@testset "Float32 hybrid interval just above a midpoint" begin
    a = 1 << 54
    h = (a + (1 << 30) + 1) // a
    n = (4, 2)
    p = ParticleSet{2,Float32}(prod(n))
    fill!(p.weight, 1.0f0)
    for (i, cell) in enumerate(CartesianIndices(n)), d = 1:2
        p.x[d][i] = cell[d] - 1
    end
    model = HybridModel(IsothermalElectrons(0.0f0))
    st = init!(cuda_hybrid_stepper(n, Float32.(n), model, resident(p); dt = h))
    @test st.dt === nextfloat(1.0f0)
    @test step!(st; dt = h).time === nextfloat(1.0f0)
end
