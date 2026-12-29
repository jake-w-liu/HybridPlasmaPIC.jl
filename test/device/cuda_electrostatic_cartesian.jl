using HybridPlasmaPIC, Test
using Serialization: serialize
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)

resident(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
resident(ps::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(resident, ps.x),
    map(resident, ps.v),
    resident(ps.weight),
    resident(ps.id),
    resident(ps.tag),
    ps.q,
    ps.m,
)
snapshot(st) = cuda_electrostatic_host_snapshot(st)
const DT = 1 / 64

function sample(n::NTuple{D}, L::NTuple{D,T}, index, count) where {D,T}
    ps = ParticleSet{D,T}(count; q = T((-1, 2, 0, 1)[index]), m = T(index))
    for p = 1:count
        for d = 1:D
            cell = mod(3p + index + d, n[d])
            z = cell + (2mod(5p + index * d, 8) + 1) / 16
            ps.x[d][p] = T(z * L[d] / n[d])
        end
        for d = 1:3
            ps.v[d][p] = T((mod(p + d + index, 7) - 3) / 32)
        end
        ps.weight[p] = T(prod(L ./ n) * (1 + mod(p, 3)) / 16)
        ps.id[p] = 100index + p
        ps.tag[p] = index
    end
    return ps
end

# The cardinal splines are evaluated from nodal distances and their
# periodic images. This includes repeated visits across two-cell axes.
basis(::NGP, r) = (-0.5 <= r < 0.5) ? 1.0 : 0.0
basis(::CIC, r) = max(1 - abs(r), 0.0)
basis(::TSC, r) = abs(r) < 0.5 ? 0.75 - r^2 : max(1.5 - abs(r), 0.0)^2 / 2
basis(::PCS, r) = abs(r) < 1 ? 2 / 3 - r^2 + abs(r)^3 / 2 : max(2 - abs(r), 0.0)^3 / 6
function clouds(ps, n, L, shape)
    return map(eachindex(ps.weight)) do p
        [
            prod(eachindex(n)) do d
                r = ps.x[d][p] * n[d] / L[d] - (I[d] - 1)
                sum(j -> basis(shape, r + j * n[d]), -1:1)
            end for I in CartesianIndices(n)
        ]
    end
end

# Direct DFT. The mode index (Nyquist,1) keeps its second derivative
# symbol while the first component vanishes.
function reference(rows, n, L, shape, background)
    clouds_by_species = map(ps -> clouds(ps, n, L, shape), rows)
    charge = fill(Float64(background), n)
    for (ps, cloud) in zip(rows, clouds_by_species), p in eachindex(ps.weight)
        charge .+= ps.q * ps.weight[p] / prod(L ./ n) .* cloud[p]
    end
    E = ntuple(_ -> zeros(n), 3)
    nodes = CartesianIndices(n)
    for I in nodes
        k = map(Tuple(I), n, L) do i, m, width
            j = i - 1
            2π * (2j == m ? 0 : 2j > m ? j - m : j) / width
        end
        k2 = sum(abs2, k)
        iszero(k2) && continue
        phase = [cispi(2sum(d -> (I[d] - 1) * (J[d] - 1) / n[d], eachindex(n))) for J in nodes]
        amplitude = sum(charge .* conj.(phase)) / prod(n)
        for d in eachindex(n)
            E[d] .+= real.((-im * k[d] * amplitude / k2) .* phase)
        end
    end
    return (; charge, E, clouds_by_species)
end

function kick!(rows, r)
    for (ps, cloud) in zip(rows, r.clouds_by_species), p in eachindex(ps.weight), d = 1:3
        ps.v[d][p] += ps.q * DT / (2ps.m) * sum(r.E[d] .* cloud[p])
    end
end

function check_state(st, rows, r, n, L, T, step)
    s = snapshot(st)
    @test s.integrator === :cuda_electrostatic_cartesian
    @test s.phase === :synchronized_integer
    @test (s.step, s.time) === (step, T(step * DT))
    @test (s.offsets === nothing) === (T === Float64)
    tol = 64eps(T)
    close(a, b) = maximum(abs, a .- b; init = 0.0) <= tol
    @test close(s.fields.rho, r.charge)
    @test all(d -> close(s.fields.E[d], r.E[d]), 1:3)
    for (ps, q) in zip(s.species, rows)
        @test ps.id == q.id && ps.tag == q.tag && ps.weight == q.weight
        @test all(d -> close(ps.x[d], q.x[d]), eachindex(n))
        @test all(d -> close(ps.v[d], q.v[d]), 1:3)
        @test all(d -> ps.v[d] == q.v[d], length(n)+1:3)
    end
    report = cuda_electrostatic_host_diagnostics(st)
    @test report.projected_gauss_error <= tol
    @test size(report.projected_parity_means) == map(k -> iseven(k) ? 2 : 1, n)
    @test maximum(abs, report.electric_mean) <= tol
    @test abs(Float64(report.integrated_grid_charge) - sum(r.charge) * prod(L ./ n)) <= tol
    kinetic = sum(ps -> ps.m * sum(ps.weight .* sum(v -> v .^ 2, ps.v)) / 2, rows)
    electric = sum(e -> sum(abs2, e), r.E) * prod(L ./ n) / 2
    @test abs(Float64(report.kinetic_energy) - kinetic) <= tol
    @test abs(Float64(report.electric_energy) - electric) <= tol
    @test report.total_energy == report.kinetic_energy + report.electric_energy
end

function compare(n, T, shape; charge_sum = nothing)
    L = ntuple(d -> T(n[d] * (1 / 4, 1 / 8, 1 / 2)[d]), length(n))
    original = [sample(n, L, i, k) for (i, k) in enumerate((9, 7, 3, 0))]
    # Deliberate winding on neutral rows with exact half-cell ties.
    for d in eachindex(n)
        original[3].x[d][1] = L[d] / (2n[d])
        original[3].v[d][1] = -2L[d] / DT
    end
    rows = map(original) do ps
        (;
            x = map(a -> Float64.(a), ps.x),
            v = map(a -> Float64.(a), ps.v),
            weight = Float64.(ps.weight),
            ps.q,
            ps.m,
            ps.id,
            ps.tag,
        )
    end
    bg = T(1 / 32)
    st = cuda_electrostatic_stepper(
        n,
        L,
        map(resident, original);
        dt = DT,
        background_charge = bg,
        shape,
        charge_sum,
    )
    @test init!(st) === st
    @test step!(st; dt = 0) === st
    @test_throws ArgumentError step!(st; dt = DT / 2)
    box = map(Float64, L)
    r = reference(rows, n, box, shape, bg)
    check_state(st, rows, r, n, box, T, 0)
    for j = 1:3
        kick!(rows, r)
        for ps in rows, d in eachindex(n)
            ps.x[d] .= mod.(ps.x[d] .+ DT .* ps.v[d], box[d])
        end
        r = reference(rows, n, box, shape, bg)
        kick!(rows, r)
        @test step!(st) === st
        check_state(st, rows, r, n, box, T, j)
    end
    return st
end

for n in ((7,), (6, 5), (4, 3, 2)), T in (Float32, Float64), shape in (NGP(), CIC(), TSC(), PCS())
    length(n) == 1 && T === Float64 && shape isa Union{CIC,TSC} && continue
    @testset "Cartesian CUDA electrostatic $n $T $shape" begin
        compare(n, T, shape)
    end
end

function restart_checks(n, T, shape)
    L = map(k -> T(k / 4), n)
    build(k) = cuda_electrostatic_stepper(n, L, resident(sample(n, L, 1, k)); dt = DT, shape)
    st = init!(build(7))
    step!(st)
    initial = snapshot(st)
    mktempdir() do dir
        raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(archive, st; rng_seed = 101)
        @test load_archive(archive).meta.backend == "CUDA"
        step!(st)
        next = snapshot(st)
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
            reader = build(0)
            @test restore!(reader, path) === reader
            @test isequal(snapshot(reader), initial)
            step!(reader)
            advanced = snapshot(reader)
            @test maximum(abs, next.fields.rho - advanced.fields.rho) <= 32eps(T)
            @test all(d -> maximum(abs, next.fields.E[d] - advanced.fields.E[d]) <= 32eps(T), 1:3)
            a, b = only(advanced.species), only(next.species)
            @test a.x == b.x && a.id == b.id && a.tag == b.tag
            @test all(d -> maximum(abs, a.v[d] - b.v[d]) <= 32eps(T), 1:3)
        end
        function reject(bad)
            serialize(raw, bad)
            @test_throws ArgumentError load_checkpoint!(st, raw)
            @test isequal(snapshot(st), next)
        end
        reject(merge(initial, (; time = nextfloat(initial.time))))
        reject(merge(initial, (; phase = :uninitialized)))
        reject(merge(initial, (; schema = 2)))
        reject(merge(initial, (configuration = merge(initial.configuration, (; dt = 2st.dt)),)))
        bad = deepcopy(initial)
        bad.fields.rho[1] += T(1 / 4)
        reject(bad)
        bad = deepcopy(initial)
        bad.fields.E[1][1] = nextfloat(bad.fields.E[1][1])
        reject(bad)
        bad = deepcopy(initial)
        bad.species[1].weight[1] *= 2
        reject(bad)
        bad = deepcopy(initial)
        bad.species[1].x[1][1] = L[1]
        reject(bad)
        if T === Float32
            bad = deepcopy(initial)
            bad.offsets[1][1][1] = 0.1
            reject(bad)
        end
        step!(st)
        @test st.step == 3
    end
    ps = only(st.species)
    fresh = resident(sample(n, L, 1, 11))
    for label in (:x, :v, :weight, :tag, :id)
        setproperty!(ps, label, getproperty(fresh, label))
    end
    @test_throws ArgumentError step!(st)
    @test init!(st, ps) === st
    @test st.step == 0 && length(only(snapshot(st).species).weight) == 11
    @test step!(st, ps) === st
    saved = snapshot(st)
    # The opening particle checks succeed. The new density cannot be
    # represented. Neither the candidate nor its drift should escape.
    weight = copy(ps.weight)
    fill!(ps.weight, floatmax(T))
    @test_throws ArgumentError step!(st)
    copyto!(ps.weight, weight)
    @test isequal(snapshot(st), saved)
    old = st.fields
    st.fields = st.candidate
    @test_throws ArgumentError step!(st)
    st.fields = old
    @test isequal(snapshot(st), saved)
    step!(st)
    @test st.step == 2
end

@testset "Cartesian electrostatic restart and rollback" begin
    restart_checks((5, 4), Float32, TSC())
    restart_checks((4, 3, 2), Float64, PCS())
end

@testset "Cartesian electrostatic admission and projected modes" begin
    n = (4, 6)
    L = (1.0f0, 1.5f0)
    ps = resident(sample(n, L, 1, 4))
    make(a = n, b = L, p = ps; kwargs...) = cuda_electrostatic_stepper(a, b, p; dt = DT, kwargs...)
    @test_throws ArgumentError make((4, 1))
    @test_throws ArgumentError make((4, 6, 3))
    @test_throws ArgumentError make(n, (1.0, 1.5))
    @test_throws ArgumentError make(n, L, [ps, ps])
    @test_throws ArgumentError make(n, L, sample(n, L, 1, 4))
    @test_throws ArgumentError make(; relativistic_c = 2)
    @test_throws ArgumentError make(; pair_supply = (; capacity = 5))
    @test_throws ArgumentError make(; background_charge = 1e-90)
    @test_throws ArgumentError make(; shape = :TSC)
    @test_throws ArgumentError cuda_electrostatic_stepper(n, L, ps; dt = 1e-90)
    @test_throws ArgumentError cuda_electrostatic_stepper(n, L, ps; dt = 0)
    for T in (Float32, Float64)
        widths = map(T, L)
        r = sample(n, widths, 1, prod(n))
        # A constant and a double checkerboard are in the nullspace.
        # Multiplying the x checkerboard by a resolved y mode leaves Ey.
        for (p, I) in enumerate(CartesianIndices(n))
            i, j = Tuple(I) .- 1
            r.x[1][p], r.x[2][p] = i / 4, j / 4
            r.weight[p] = (2 + (-1)^(i + j) / 4 + (-1)^i * cospi(j / 3) / 8) / 16
        end
        st = init!(cuda_electrostatic_stepper(n, widths, resident(r); dt = DT, shape = NGP()))
        s = snapshot(st)
        @test maximum(abs, s.fields.E[1]) <= 4eps(T)
        @test all(iszero, s.fields.E[3])
        expected = [-(-1)^i * sinpi(j / 3) * 1.5 / (16π) for i = 0:3, j = 0:5]
        @test maximum(abs, s.fields.E[2] .- expected) <= 4eps(T)
        diagnostics = cuda_electrostatic_host_diagnostics(st)
        @test diagnostics.projected_parity_means == [-2.25 -1.75; -1.75 -2.25]
        @test diagnostics.projected_gauss_error <= 8eps(T)
    end
end

@testset "Large null modes and a unit charged sheet $T $n" for T in (Float32, Float64),
    n in ((7,), (7, 4), (7, 4, 2))

    # The second and third axes span several joint parity classes.
    # The wide classes carry a DC or checkerboard of 1/eps. Others
    # carry only the unit sheet, whose electric field is independent
    # of both transverse coordinates.
    for sheet in (0, 1), policy in (nothing, :signed_bins)
        row = ParticleSet{length(n),T}(prod(n); q = 1, m = 1)
        expected = zeros(Float64, n)
        for (p, I) in enumerate(CartesianIndices(n))
            for d in eachindex(n)
                row.x[d][p] = I[d] - 1
            end
            level = length(n) >= 2 && iseven(I[2]) ? zero(T) : inv(eps(T))
            length(n) == 3 && iseven(I[3]) && (level /= 2)
            row.weight[p] = level + (I[1] == 2 ? sheet : 0)
            expected[I] = sheet * sum(k -> sinpi(2k * (I[1] - 2) / 7) / (π * k), 1:3)
        end
        st = cuda_electrostatic_stepper(
            n,
            T.(n),
            resident(row);
            dt = DT,
            shape = NGP(),
            charge_sum = policy,
        )
        for state in (init!, step!)
            s = snapshot(state(st))
            @test vec(s.fields.rho) == row.weight
            @test maximum(abs, s.fields.E[1] .- expected) <= 32eps(T)
            @test all(d -> maximum(abs, s.fields.E[d]) <= 32eps(T), 2:3)
            @test cuda_electrostatic_host_diagnostics(st).projected_gauss_error <= 64eps(T)
            iszero(sheet) && @test all(a -> all(iszero, a), s.fields.E)
            if state === step!
                @test maximum(abs, only(s.species).v[1] .- DT .* vec(expected)) <= 32eps(T) * DT
            end
        end
    end
end

include("support/cuda_electrostatic_signed.jl")
include("support/cuda_electrostatic_proper.jl")

@testset "A small flight and a Float32 midpoint keep their low words" begin
    h = Float32(65281 * 2.0^-22)
    p = ParticleSet{1,Float32}(4; q = 0, m = 1)
    p.x[1] .= (2.0f0^-70, 0, 4, 4)
    p.v[1] .= (257, 257, 2.0f0^-64, 0)
    st = init!(cuda_electrostatic_stepper((5,), (8.0f0,), resident(p); dt = h))
    saved = snapshot(step!(st))
    # The exact Float32 product 257h equals 4 + 2^-22. The first
    # opening position tips the tie by less than a Float64 spacing.
    @test only(saved.species).x[1] == Float32[nextfloat(4.0f0), 4, 4, 4]
    @test only(saved.offsets)[1] == [-2.0^-22 + 2.0^-70, 2.0^-22, Float64(h) * 2.0^-64, 0]
    mktempdir() do dir
        path = joinpath(dir, "flight.raw")
        save_checkpoint(path, st)
        expected = snapshot(step!(st))
        load_checkpoint!(st, path)
        @test isequal(snapshot(step!(st)), expected)
        bad = deepcopy(saved)
        only(bad.offsets)[1][4] = nextfloat(2.0^-22)
        serialize(path, bad)
        @test_throws "outside its rounding interval" load_checkpoint!(st, path)
        @test isequal(snapshot(st), expected)
    end
end

@testset "Neutral Cartesian markers drift through an unresolved electric sample" for (
    T,
    D,
    charge_sum,
    relativistic_c,
) in (
    (Float64, 1, :signed_bins, nothing),
    (Float32, 2, nothing, nothing),
    (Float64, 3, :signed_bins, 2.0),
)
    # E along the four-node axis equals (0, Q/pi, 0, -Q/pi) on the
    # source line. One tracer starts at x, another reaches x after
    # drifting. Neither kick of a neutral marker needs the lost sample.
    x, Q = T === Float32 ? (2.0f0^-70, 2.0f0^-90) : (0x1p-540, 0x1p-550)
    n = ntuple(d -> d == D ? 4 : 2, D)
    source = ParticleSet{D,T}(1)
    source.weight[1], source.id[1] = Q, 3
    tracer = ParticleSet{D,T}(2; q = 0, m = 1)
    tracer.weight .= 1
    tracer.id .= (1, 2)
    tracer.x[D][1], tracer.v[D][2] = x, x
    st = init!(
        cuda_electrostatic_stepper(
            n,
            T.(n),
            map(resident, [tracer, source]);
            dt = one(T),
            charge_sum,
            relativistic_c,
        ),
    )
    before = snapshot(st)
    field = before.fields.E[D]
    e = field[1+2^(D-1)]
    @test e ≈ Q / π rtol = 8eps(T)
    @test iszero(first(field)) && iszero(x * e)
    after = snapshot(step!(st))
    @test after.step == 1 && after.time == one(T)
    @test after.fields == before.fields
    @test first(after.species).x[D] == T[x, x]
    @test isequal(first(after.species).v, first(before.species).v)
    mktempdir() do dir
        path = joinpath(dir, "neutral.raw")
        save_checkpoint(path, st)
        step!(st)
        load_checkpoint!(st, path)
        @test isequal(snapshot(st), after)
    end
end
