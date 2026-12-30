using HybridPlasmaPIC, Test
using Serialization: serialize
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
device(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
device(p::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(device, p.x),
    map(device, p.v),
    device(p.weight),
    device(p.id),
    device(p.tag),
    p.q,
    p.m,
)

# Rotating transverse B has J = -kB, uniform magnetic pressure and
# zero ideal force. Resistivity must decay the field and heat pe while
# leaving every ion at rest. The exact spatial eigenmode has four nodes
# per turn, avoiding any approximation of the trigonometric samples.
function helical_trial(n::NTuple{D}, T, compensated) where {D}
    p = ParticleSet{D,T}(prod(n); q = 1, m = 1)
    fill!(p.weight, one(T))
    for (j, I) in enumerate(CartesianIndices(n)), a = 1:D
        p.x[a][j] = I[a] - 1
    end
    h = T(1 / 16)
    k = pi / 2
    eta = T(1 / 4)
    gamma = T(3 / 2)
    B = (
        zeros(T, n),
        [T(cospi((I[1] - 1) / 2)) for I in CartesianIndices(n)],
        [T(sinpi((I[1] - 1) / 2)) for I in CartesianIndices(n)],
    )
    coord = compensated ? :compensated : nothing
    make(; law = TransportElectrons(gamma), resist = eta, hyper = 0, rows = [device(p)], dt = h) =
        cuda_hybrid_stepper(
            n,
            T.(n),
            HybridModel(law; η = resist, ηH = hyper),
            rows;
            dt,
            NB = 2,
            shape = NGP(),
            B = map(device, B),
            pe = device(fill(T(1 / 32), n)),
            particle_coordinates = coord,
        )
    @test_throws ArgumentError make(hyper = 1 / 32)
    @test_throws ArgumentError make(rows = [device(p), device(p)])
    @test_throws ArgumentError make(dt = T(16))
    @test_throws ArgumentError make(law = EvolvingElectrons(gamma))
    @test_throws ArgumentError cuda_camcl_stepper(
        n,
        T.(n),
        HybridModel(TransportElectrons(gamma); η = eta),
        device(p);
        dt = h,
        shape = NGP(),
    )
    snap = cuda_hybrid_host_snapshot
    st = init!(make())
    initial = snap(st)
    @test initial.schema == (compensated ? 42 : 40)
    @test initial.last_dissipation === nothing
    @test all(isone, initial.fields.n)
    for c = 1:3
        @test maximum(abs, initial.fields.J[c] .+ k .* B[c]) < 12eps(T)
        @test initial.fields.E[c] == eta .* initial.fields.J[c]
    end
    step!(st; dt = zero(T))
    @test isequal(snap(st), initial)
    @test_throws ArgumentError step!(st; dt = T(16))
    @test isequal(snap(st), initial)
    step!(st)
    first_step = snap(st)
    @test first_step.last_dissipation == (speed = 0.0, field = 1.0, inverse_density = 1.0)
    @test first_step.opening.B == B
    @test first_step.opening.pe == initial.fields.pe
    @test all(a -> all(iszero, a), only(first_step.species).v)
    @test only(first_step.species).x == p.x
    @test all(isone, first_step.fields.n)
    # Scalar RK step with the same subcycling, independent of solver code.
    a, pe = 1.0, 1 / 32
    z = -Float64(eta) * k^2 * Float64(h) / 2
    for _ = 1:2
        b = a + z * a / 2
        c = a + z * b / 2
        d = a + z * c
        pe -= (gamma - 1) * z * (a^2 + 2b^2 + 2c^2 + d^2) / 6
        a += z * (a + 2b + 2c + d) / 6
    end
    for c = 1:3
        @test maximum(abs, first_step.fields.B[c] .- a .* B[c]) < 20eps(T)
    end
    @test maximum(abs, first_step.fields.pe .- pe) < 20eps(T)
    @test minimum(first_step.fields.pe) > 1 / 32
    @test abs(a - exp(2z)) < 1e-9
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        # Zero fields replay identically under either Fourier policy.
        # A missing tag must not select arithmetic from before this schema.
        for resist in (zero(T), eta)
            cold = make(; resist)
            foreach(a -> fill!(a, zero(T)), cold.fields.B)
            fill!(cold.fields.pe, zero(T))
            start = snap(init!(cold))
            @test start.configuration.fourier === :derivative_null_v1
            configuration = Base.structdiff(start.configuration, (; fourier = nothing))
            serialize(raw, (; start..., configuration))
            @test_throws ArgumentError load_checkpoint!(cold, raw)
            @test isequal(snap(cold), start)
        end
        let cold = make()
            foreach(a -> fill!(a, zero(T)), cold.fields.B)
            fill!(cold.fields.pe, one(T))
            step!(init!(cold))
            legal = snap(cold)
            forged = deepcopy(legal)
            forged.opening.pressure_error[1] =
                forged.pressure_error[1] = (T === Float32 ? eps(1.0) : eps(1.0) / 4)
            @test T.(legal.fields.pe .+ forged.pressure_error) == legal.fields.pe
            serialize(raw, forged)
            archive_run(arc, cold; rng_seed = 272)
            HybridPlasmaPIC.save_run(arc, forged, HybridPlasmaPIC.load_run(arc).meta)
            for (reader, path) in ((load_checkpoint!, raw), (load_archive!, arc))
                @test_throws "invalid initial Cartesian pressure accumulator" reader(cold, path)
                @test isequal(snap(cold), legal)
            end
        end
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 267)
        step!(st; dt = h / 2)
        expected = snap(st)
        for (restore, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            other = init!(make())
            restore(other, path)
            @test isequal(snap(other), first_step)
            step!(other; dt = h / 2)
            @test isequal(snap(other), expected)
        end
        zero_eta = init!(make(resist = zero(T)))
        ideal = init!(make(resist = zero(T), law = EvolvingElectrons(gamma)))
        step!(zero_eta)
        step!(ideal)
        @test snap(zero_eta).schema == (compensated ? 41 : 39)
        @test isequal(snap(zero_eta).fields, snap(ideal).fields)
        @test isequal(snap(zero_eta).species, snap(ideal).species)
        @test_throws ArgumentError load_checkpoint!(zero_eta, raw)
        let total = first_step.fields.pe .+ first_step.pressure_error
            @test T.(total) == first_step.fields.pe
            @test all(iszero, first_step.opening.pressure_error)
            @test maximum(abs, total .- pe) < 2eps(T)
            @test !haskey(snap(zero_eta), :pressure_error)
            wrong_final, wrong_start, wrong_initial = deepcopy.((first_step, first_step, initial))
            wrong_final.pressure_error[1] += eps(1.0) / 8
            wrong_start.opening.pressure_error[1] += 1 / 128
            wrong_initial.opening.pressure_error[1] = eps(1.0) / 8
            wrong_initial.pressure_error[1] = wrong_initial.opening.pressure_error[1]
            for bad in (
                wrong_final,
                wrong_start,
                wrong_initial,
                (; first_step..., pressure_error = first_step.opening.pressure_error),
                Base.structdiff(first_step, (; pressure_error = nothing)),
            )
                serialize(raw, bad)
                @test_throws ArgumentError load_checkpoint!(st, raw)
                @test isequal(snap(st), expected)
            end
        end
        for snapshot in (initial, first_step)
            @test all(a -> all(iszero, a), snapshot.Eforce)
            badforce = deepcopy(snapshot)
            badforce.Eforce[2][1] = T(1 / 32)
            serialize(raw, badforce)
            @test_throws "ideal force replay" load_checkpoint!(st, raw)
            @test isequal(snap(st), expected)
        end
        badp, bade = deepcopy(first_step), deepcopy(first_step)
        badp.opening.pe[1] += T(1 / 128)
        bade.fields.E[2][1] += T(1 / 128)
        rates = (; first_step.last_dissipation..., speed = 1 / 64)
        for bad in
            (badp, bade, (; first_step..., last_dissipation = rates), (; first_step..., schema = 7))
            serialize(raw, bad)
            @test_throws ArgumentError load_checkpoint!(st, raw)
            @test isequal(snap(st), expected)
        end
        old = read(arc)
        fill!(st.fields.opening.pe, zero(T))
        @test_throws ArgumentError archive_run(arc, st; rng_seed = 267)
        @test read(arc) == old
        load_archive!(st, arc)
        @test isequal(snap(st), first_step)
    end
end

@testset "Ohmic helical decay, heat, force and restart $n $T" for (n, T, compensated) in (
    ((8,), Float32, false),
    ((8, 2), Float32, true),
    ((8, 2, 2), Float64, false),
)
    helical_trial(n, T, compensated)
end

# In the large step the staggered velocity is exactly 1 in real
# arithmetic. The first two RK trial pressures stay above 0.018 and the
# third falls below -0.13 despite satisfying the magnetic stability bound.
@testset "Late pressure rejection and changed-count continuation $T" for T in (Float32, Float64)
    n, h = (4,), T(3 / 2)
    k = T(pi / 2)
    p = ParticleSet{1,T}(4)
    p.x[1] .= 0:3
    p.v[1] .= 1 .- (h * k / 8) .* T[0, 1, 0, -1]
    B = (zeros(T, 4), T[1, 0, -1, 0] ./ 32, T[0, 1, 0, -1] ./ 32)
    pe = T[9, 5, 1, 5] ./ 16
    m = HybridModel(TransportElectrons(T(1.5)); η = 1 / 16)
    build(rows) = init!(
        cuda_hybrid_stepper(
            n,
            T.(n),
            m,
            device(rows);
            dt = h,
            shape = NGP(),
            B = map(device, B),
            pe = device(pe),
        ),
    )
    snap = cuda_hybrid_host_snapshot
    st = build(p)
    first = snap(st)
    @test_throws "pressure trial rejected category 10" step!(st)
    @test isequal(snap(st), first)
    step!(st; dt = h / 8)
    accepted = snap(st)
    @test isequal(accepted, snap(step!(build(p); dt = h / 8)))
    @test minimum(accepted.fields.pe) > T(1 / 16)
    report = cuda_hybrid_host_diagnostics(st)
    @test report.ohm_dissipation.last_frozen_rates == accepted.last_dissipation
    @test report.represented_electron_internal_exact ==
          2 * sum(Rational{BigInt}, accepted.fields.pe)
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 269)
        expected = snap(step!(st; dt = h / 16))
        stale = ParticleSet{1,T}(8)
        stale.x[1] .= repeat(T[0, 1, 2, 3], 2)
        for (loader, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            receiver = build(stale)
            @test all(==(2), snap(receiver).fields.n)
            loader(receiver, path)
            @test isequal(snap(receiver), accepted)
            @test isequal(snap(step!(receiver; dt = h / 16)), expected)
        end
    end
end

function scaled_source!(out, valid, js, etas)
    i = Int(CUDA.threadIdx().x)
    if i <= length(out)
        @inbounds begin
            j = js[i]
            out[i], valid[i] = K._cx_ohmic_heat((j, j, j), etas[i], eltype(out)(1.5))
        end
    end
    return nothing
end
@testset "Scaled Joule source $T" for T in (Float32, Float64)
    e = T === Float32 ? 90 : 600
    high, low = ldexp(one(T), e), ldexp(one(T), -e)
    js = device(T[high, low, high, low, 0])
    etas = device(T[low, high, high, low, high])
    out = similar(js)
    valid = device(fill(false, 5))
    CUDA.@cuda fastmath = false threads = 5 scaled_source!(out, valid, js, etas)
    CUDA.synchronize()
    @test Array(valid) == [true, true, false, false, true]
    @test Array(out)[[1, 2, 5]] == T[1.5high, 1.5low, 0]
end

# Balance -u×B + J×B by grad(p). Adding eta*J first then subtracting
# grad(p) loses the entire electric field on the even x nodes.
@testset "Balanced pressure retains the Ohmic field $T" for T in (Float32, Float64)
    n = (4, 4)
    k, eta = T(pi / 2), T(1 / 4)
    A = ldexp(one(T), T === Float32 ? 30 : 60)
    p = ParticleSet{2,T}(prod(n))
    fill!(p.weight, one(T))
    sinx = T[0, 1, 0, -1]
    cosx = T[1, 0, -1, 0]
    B = (zeros(T, n), zeros(T, n), zeros(T, n))
    pe = zeros(T, n)
    current = zeros(T, n)
    for (row, I) in enumerate(CartesianIndices(n))
        x, y = Tuple(I)
        p.x[1][row], p.x[2][row] = x - 1, y - 1
        B[3][I] = 1 + sinx[y] / 2
        pe[I] = A * (2 + sinx[x])
        current[I] = k * cosx[y] / 2
        p.v[1][row] = current[I]
        p.v[2][row] = -A * k * cosx[x] / B[3][I]
    end
    st = cuda_hybrid_stepper(
        n,
        T.(n),
        HybridModel(TransportElectrons(T(1.5)); η = eta),
        device(p);
        dt = inv(A) / 64,
        shape = NGP(),
        B = map(device, B),
        pe = device(pe),
    )
    f = cuda_hybrid_host_snapshot(init!(st)).fields
    @test all(isone, f.n)
    @test f.J[1] == current
    @test f.gradp[1] == repeat(A * k .* cosx, 1, 4)
    @test f.E[1] == eta .* current
    @test all(iszero, f.E[2])
    @test all(iszero, f.E[3])
    @test (A * k + eta * k / 2) - A * k == 0
end

@testset "Accumulated Joule work $T" for T in (Float32, Float64)
    denominator = T === Float32 ? 512 : 2^23
    p = ParticleSet{1,T}(4)
    p.x[1] .= 0:3
    row = ParticleSet{1,T}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
    B = map(device, (zeros(T, 4), T[1, 0, -1, 0] ./ denominator, T[0, 1, 0, -1] ./ denominator))
    m = HybridModel(TransportElectrons(T(1.5)); η = 1 / 4)
    st = init!(
        cuda_hybrid_stepper(
            (4,),
            (T(4),),
            m,
            row;
            dt = T(1 / 64),
            NB = 2,
            B,
            pe = device(ones(T, 4)),
            shape = NGP(),
        ),
    )
    for _ = 1:64
        step!(st)
    end
    s = cuda_hybrid_host_snapshot(st)
    value = 1 - expm1(-pi^2 / 8) / (4 * denominator^2)
    @test s.time == 1
    @test all(a -> all(iszero, a), only(s.species).v)
    @test T(value) > 1 + 5eps(T)
    @test all(==(T(value)), s.fields.pe)
    @test maximum(abs, s.fields.pe .+ s.pressure_error .- value) < 1e-11
end

# A small ideal kick can lie below half an ulp of eta*J. At x=2,y=0
# the magnetic field is zero and the pressure force points along x.
@testset "Finite kick beneath the resistive field $T" for T in (Float32, Float64)
    n = (4, 4)
    p = ParticleSet{2,T}(16)
    a = ldexp(one(T), T === Float32 ? -30 : -60)
    h, k, eta = T(1 / 64), T(pi / 2), T(1 / 4)
    wave = T[0, 1, 0, -1]
    pe = zeros(T, n)
    B = ntuple(_ -> zeros(T, n), 3)
    for (j, I) in enumerate(CartesianIndices(n))
        x, y = Tuple(I)
        p.x[1][j], p.x[2][j] = x - 1, y - 1
        pe[I] = a * (2 + wave[x])
        B[3][I] = wave[y] / 2
    end
    m = HybridModel(TransportElectrons(T(1.5)); η = eta)
    st = init!(
        cuda_hybrid_stepper(
            n,
            T.(n),
            m,
            device(p);
            dt = h,
            shape = NGP(),
            B = map(device, B),
            pe = device(pe),
        ),
    )
    f = cuda_hybrid_host_snapshot(st).fields
    @test f.gradp[1][3, 1] == -k * a
    @test f.J[1][3, 1] == k / 2
    @test f.E[1][3, 1] == eta * f.J[1][3, 1]
    step!(st)
    v = only(cuda_hybrid_host_snapshot(st).species).v
    @test v[1][3] == h * k * a / 2
    @test v[1][3] > 0
end

@testset "Carry and force policy" begin
    # Three weighted updates with h=1 total exactly one ulp. Each separate
    # increment is 2^-52/3, which no finite pair of binary numbers can equal.
    function carry_nondyadic!(p, low, h, n)
        i = Int(CUDA.threadIdx().x)
        sign = i == 1 ? 1.0 : -1.0
        a, b = 1.5, 0.0
        for _ = 1:n
            a, b, ok = K._cx_pressure_sum(
                a,
                b,
                (1.0, -0.5, sign * 0x1p-52, 0.0),
                HybridPlasmaPIC._RK4Affine{Float64}(h, h / 6, 6, true),
            )
            if !ok
                a = NaN
            end
        end
        @inbounds p[i], low[i] = a, b
        return nothing
    end
    @testset "Signed pressure carry h=$h" for (h, n) in ((0.75, 4), (1.0, 3), (1 / 64, 192))
        p, low = device(zeros(2)), device(zeros(2))
        CUDA.@cuda fastmath = false threads = 2 carry_nondyadic!(p, low, h, n)
        @test Array(p) == [nextfloat(1.5), prevfloat(1.5)]
        @test maximum(abs, Array(low)) < 0x1p-100
    end

    function probe_accumulation!(p, low)
        i = Int(CUDA.threadIdx().x)
        sign = i == 1 ? 1.0 : -1.0
        rates = (sign, sign * 0x1p-54, sign * (-0.5 + 0x1p-54), 0.0)
        op = HybridPlasmaPIC._RK4Affine{Float64}(0.75, 0.125, 6, true)
        a, b = 1.5, 0.0
        for _ = 1:8
            a, b, ok = K._cx_pressure_sum(a, b, rates, op)
            ok || (a = NaN)
        end
        @inbounds p[i], low[i] = a, b
        return nothing
    end

    @testset "Nonzero cancellation in a pressure increment" begin
        p, low = device(zeros(2)), device(zeros(2))
        CUDA.@cuda fastmath = false threads = 2 probe_accumulation!(p, low)
        @test Array(p) == [nextfloat(1.5), prevfloat(1.5)]
        @test all(iszero, Array(low))
    end

    # The receiving stepper's previously accepted bank becomes the scratch
    # bank during restore. Reinitializing a historical state must fill it
    # using the new policy before advertising a fresh direct-force snapshot.
    @testset "Reinitialize a pre-recoil record $T" for T in (Float32, Float64)
        function make_recoil_case(speed, guide)
            p = ParticleSet{1,T}(4)
            p.x[1] .= 0:3
            fill!(p.v[1], T(speed))
            B = (zeros(T, 4), zeros(T, 4), fill(T(guide), 4))
            return init!(
                cuda_hybrid_stepper(
                    (4,),
                    (T(4),),
                    HybridModel(IsothermalElectrons(zero(T)); η = 1 / 4),
                    device(p);
                    shape = NGP(),
                    B = map(device, B),
                    dt = T(1 / 64),
                ),
            )
        end
        cold = cuda_hybrid_host_snapshot(make_recoil_case(0, 0))
        legacy = Base.structdiff(cold, (; Eforce = nothing))
        config = Base.structdiff(cold.configuration, (; recoil = nothing))
        legacy = (; legacy..., configuration = config)
        mktempdir() do dir
            path = joinpath(dir, "old")
            receiver = make_recoil_case(1 / 4, 1)
            before = cuda_hybrid_host_snapshot(receiver)
            for discard in ((; ngp = nothing), (; fourier = nothing))
                configuration = Base.structdiff(cold.configuration, discard)
                serialize(path, (; cold..., configuration))
                @test_throws ArgumentError load_checkpoint!(receiver, path)
                @test isequal(cuda_hybrid_host_snapshot(receiver), before)
            end
            serialize(path, legacy)
            @test all(==(T(1 / 4)), cuda_hybrid_host_snapshot(receiver).Eforce[2])
            load_checkpoint!(receiver, path)
            @test isequal(cuda_hybrid_host_snapshot(receiver), legacy)
            init!(receiver)
            @test all(iszero, Array(receiver.fields.Eforce[2]))
            @test isequal(cuda_hybrid_host_snapshot(receiver), cold)
            @test step!(receiver) === receiver
        end
    end

    # The second ideal component has a signed zero. The Laplacian belongs
    # only to the induction field and must not change the ideal zero sign.
    @testset "Opening force replay with negative Laplacian $T" for T in (Float32, Float64)
        vec(x, y, z) = map(a -> device(T[a]), (x, y, z))
        U, B, J = vec(0, 0, 0), vec(0, 0, 2), vec(0, -0.5, -1)
        grad, inverse, z = (device(T[0]),), device(T[1]), zero(T)
        E, F, opening = vec(0, 0, 0), vec(0, 0, 0), vec(0, 0, 0)
        status = device(zeros(Int64, 3))
        lap = vec(0, -1, 1)
        CUDA.@cuda fastmath = false threads = 1 K._ch_ohm!(
            status,
            E,
            U,
            B,
            J,
            grad,
            inverse,
            z,
            T(1 / 128),
            lap,
            nothing,
            F,
            Val(true),
            1,
        )
        CUDA.@cuda fastmath = false threads = 1 K._ch_ohm!(
            status,
            opening,
            U,
            B,
            J,
            grad,
            inverse,
            z,
            z,
            nothing,
            nothing,
            nothing,
            Val(true),
            1,
        )
        @test all(iszero, Array(status))
        @test only(Array(E[2])) == T(1 / 128)
        @test iszero(only(Array(F[2])))
        @test isequal(map(Array, F), map(Array, opening))
    end
end

@testset "Hall balance" begin
    @testset "Transverse Hall balance $T $r $live" for T in (Float32, Float64),
        r in (0, 1, 2),
        live in (true, false)

        k, h = T(pi / 2), T(1 / 16)
        δ = T === Float32 ? T(2.0^-26) : T(2.0^-55)
        # B=(0,C+δS,C-S), J=(0,k*(S+C), k*(δ*C-S)).
        C, S = T[1, 0, -1, 0], T[0, 1, 0, -1]
        p = ParticleSet{1,T}(8; q = 1, m = 1)
        p.x[1] .= repeat(T[0, 1, 2, 3], 2)
        fill!(p.weight, T(0.5))
        p.v[2][5:8] .= 2k .* (S .+ C)
        p.v[3][5:8] .= (2r * k) .* (δ .* C .- S)
        B = (zeros(T, 4), C .+ δ .* S, C .- S)
        law = live ? TransportElectrons(T(1.5)) : IsothermalElectrons(zero(T))
        st = init!(
            cuda_hybrid_stepper(
                (4,),
                (T(4),),
                HybridModel(law; η = 1 / 4),
                device(p);
                dt = h,
                shape = NGP(),
                B = map(device, B),
            ),
        )
        a = cuda_hybrid_host_snapshot(st)
        f = a.fields
        @test all(isone, f.n)
        @test f.J[2] == k .* (S .+ C)
        @test f.J[3] == k .* (δ .* C .- S)
        @test f.ui[2] == f.J[2]
        @test f.ui[3] == r .* f.J[3]
        # Exact per-node represented force. At x=0 both large products are k.
        expected = (r - 1) * k * δ
        @test f.E[1][1] == expected
        @test a.Eforce[1][1] == expected
        step!(st)
        first = only(cuda_hybrid_host_snapshot(st).species).v[1][1]
        @test first == (h / 2) * expected
    end


    # Four nodes exactly sample the sine. At x = 0, 2 the two large
    # contributions cancel and the normal Hall force remains. An initially
    # transversely stationary marker observes precisely h*Eforce/2 after priming and Boris.
    @testset "Hall kick beneath pressure balance $T $live $along" for T in (Float32, Float64),
        live in (true, false),
        along in (0, 1)

        A, k, h = ldexp(one(T), T === Float32 ? -30 : -60), T(pi / 2), T(1 / 16)
        C, S = T[1, 0, -1, 0], T[0, 1, 0, -1]
        n = live ? ones(T, 4) : 2 .+ S
        p = ParticleSet{1,T}(8)
        p.x[1] .= repeat(T[0, 1, 2, 3], 2)
        p.weight .= repeat(n ./ 2, 2)
        p.v[2][5:8] .= -2k .* C ./ n
        fill!(p.v[3], T(along))  # Constant flow along Bz leaves the kick unchanged.
        B = (zeros(T, 4), zeros(T, 4), A .* (1 .+ S ./ 2))
        pe = live ? device(A .* (2 .+ S)) : nothing
        law = live ? TransportElectrons(T(1.5)) : IsothermalElectrons(A)
        st = init!(
            cuda_hybrid_stepper(
                (4,),
                (T(4),),
                HybridModel(law; η = 1 / 4),
                device(p);
                shape = NGP(),
                B = map(device, B),
                pe,
                dt = h,
            ),
        )
        first = cuda_hybrid_host_snapshot(st)
        f = first.fields
        expected = -(k * A^2 / 2) .* C ./ n
        @test f.n == n
        @test f.J[2] == -(k * A / 2) .* C
        @test f.gradp[1] == (k * A) .* C
        @test f.E[1] == expected
        @test f.E[2] == f.J[2] ./ 4
        @test first.Eforce[1] == expected
        @test all(!iszero, expected[[1, 3]])
        step!(st)
        @test only(cuda_hybrid_host_snapshot(st).species).v[1][1:4] == (h / 2) .* expected
    end

    # In this four-node helix the motional field cancels eta*J exactly.
    # Hall induction remains nonzero, even though the stored force plus
    # eta*J rounds to zero in both transverse components.
    @testset "Hall field beneath opposing Ohmic and motional terms $T" for T in (Float32, Float64)
        A, k, eta = ldexp(one(T), T === Float32 ? -30 : -60), T(pi / 2), T(1 / 4)
        U, V = T[1, -1, -1, 1], T[1, 1, -1, -1]
        p = ParticleSet{1,T}(4)
        p.x[1] .= 0:3
        p.v[2] .= (eta * k) .* V
        p.v[3] .= -(eta * k) .* U
        B = (fill(A, 4), A .* U, A .* V)
        st = init!(
            cuda_hybrid_stepper(
                (4,),
                (T(4),),
                HybridModel(TransportElectrons(T(1.5)); η = eta),
                device(p);
                shape = NGP(),
                B = map(device, B),
                pe = device(ones(T, 4)),
                dt = T(1 / 16),
            ),
        )
        s = cuda_hybrid_host_snapshot(st)
        for c = 2:3
            @test s.fields.J[c] == -k .* B[c]
            @test s.Eforce[c] == -eta .* s.fields.J[c]
        end
        @test s.fields.E[2] == -(k * A^2) .* V
        @test s.fields.E[3] == (k * A^2) .* U
    end
end

@testset "Weak forces and constant transverse backgrounds" begin
    snap = cuda_hybrid_host_snapshot
    function helix(T, flow, replay)
        p = ParticleSet{1,T}(4)
        p.x[1] .= 0:3
        fill!(p.v[2], T(flow))
        fill!(p.v[3], T(flow))
        A = replay ? one(T) : ldexp(one(T), T === Float32 ? -30 : -60)
        C, S = T[1, 0, -1, 0], T[0, 1, 0, -1]
        B = replay ? (zeros(T, 4), C - S, C + S) : (ones(T, 4), A * C, A * S)
        m = HybridModel(TransportElectrons(T(1.5)); η = 1 / 4)
        st = init!(
            cuda_hybrid_stepper(
                (4,),
                (T(4),),
                m,
                device(p);
                shape = NGP(),
                NB = replay ? 1 : 2,
                B = map(device, B),
                pe = device(fill(A^2 / 32, 4)),
                dt = T(1 / 16),
            ),
        )
        step!(st)
        return st, A
    end
    @testset "Magnetic mode beneath uniform flow $T" for T in (Float32, Float64)
        for flow in (0, 1)
            st, A = helix(T, flow, false)
            s = snap(st)
            b = complex.(s.fields.B[2], s.fields.B[3]) ./ A
            p = Float64.(s.fields.pe) ./ Float64(A)^2 .- 1 / 32
            z = (im - 1 / 4) * (pi / 2)^2 / 32
            amp, heat = 1.0 + 0im, 0.0
            # A moving cold ion responds to the guide field. With no bulk
            # flow the first staggered kick gives u/A = i*k*h/2. At unit
            # flow that increment is below the grid precision in each cell.
            u = iszero(flow) ? im * (pi / 2) / 32 : 0im
            source = im * (pi / 2) * u / 32
            measured =
                complex.(Float64.(s.opening.ui[2]) .- flow, Float64.(s.opening.ui[3]) .- flow) ./ A
            @test maximum(abs, measured .- u .* [1, im, -1, -im]) < 64eps(T)
            for _ = 1:2
                r = amp + (z * amp + source) / 2
                q = amp + (z * r + source) / 2
                t = amp + z * q + source
                heat += -real(z) * (abs2(amp) + 2abs2(r) + 2abs2(q) + abs2(t)) / 12
                amp += z * (amp + 2r + 2q + t) / 6 + source
            end
            observed = maximum(abs, b .- amp .* [1, im, -1, -im])
            @test all(isone, s.opening.n)
            @test maximum(abs, s.opening.ui[2] .- flow) <= A
            @test observed < 64eps(T)
            @test maximum(abs, p .- heat) < 64eps(T)
        end
    end
    @testset "Primed restart needs the ideal force $T" for T in (Float32, Float64)
        st, _ = helix(T, 0, true)
        legal = snap(st)
        edit = deepcopy(legal)
        edit.fields.ui[1][1] = ldexp(one(T), T === Float32 ? -30 : -60)
        @test iszero(legal.fields.ui[1][1])
        mktempdir() do dir
            raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
            serialize(raw, edit)
            archive_run(arc, st; rng_seed = 275)
            HybridPlasmaPIC.save_run(arc, edit, HybridPlasmaPIC.load_run(arc).meta)
            for (reader, path) in ((load_checkpoint!, raw), (load_archive!, arc))
                dest, _ = helix(T, 0, true)
                @test_throws ArgumentError reader(dest, path)
                @test isequal(snap(dest), legal)
            end
        end
    end
    @testset "Weak prescribed force $T" for T in (Float32, Float64)
        p = ParticleSet{2,T}(16)
        a = ldexp(one(T), T === Float32 ? -30 : -60)
        wave = T[0, 1, 0, -1]
        n = (4, 4)
        B = ntuple(_ -> zeros(T, n), 3)
        for (j, I) in enumerate(CartesianIndices(n))
            x, y = Tuple(I)
            p.x[1][j], p.x[2][j] = x - 1, y - 1
            p.weight[j] = 2 + wave[x]
            B[3][I] = wave[y] / 2
        end
        h = T(1 / 64)
        for (eta, hyper) in ((0.0, 0.0), (1 / 4, 0.0), (0.0, 1 / 256), (1 / 4, 1 / 256))
            m = HybridModel(IsothermalElectrons(a); η = eta, ηH = hyper)
            st = init!(
                cuda_hybrid_stepper(
                    n,
                    T.(n),
                    m,
                    device(p);
                    dt = h,
                    shape = NGP(),
                    B = map(device, B),
                ),
            )
            if !iszero(eta) || !iszero(hyper)
                saved = snap(st)
                @test saved.configuration.recoil === :direct_ideal
                @test saved.Eforce[1][3, 1] == T(pi / 2) * a / 2
                mktempdir() do dir
                    file = joinpath(dir, "force")
                    for bad in (
                        Base.structdiff(saved, (; Eforce = nothing)),
                        (;
                            saved...,
                            configuration = Base.structdiff(
                                saved.configuration,
                                (; recoil = nothing),
                            ),
                        ),
                    )
                        serialize(file, bad)
                        @test_throws ArgumentError load_checkpoint!(st, file)
                        @test isequal(snap(st), saved)
                    end
                end
            end
            step!(st)
            speed = only(snap(st).species).v[1][3]
            expected = h * T(pi / 2) * a / 4
            @test speed == expected
        end
    end
end

@testset "Frozen magnetic maxima $T" for T in (Float32, Float64)
    for n in ((1,), (255,), (256,), (257,), (255, 257), (256, 256), (65537,), (67, 19, 77))
        buf() = device(fill(complex(T(NaN)), n))
        fft = (
            inputs = ntuple(_ -> buf(), 3),
            accumulator = buf(),
            decision = device(fill(T(NaN), 4)),
        )
        v = ntuple(_ -> zeros(T, n), 3)
        b = ntuple(_ -> zeros(T, n), 3)
        q = ones(T, n)
        for j = 1:3
            v[j][max(1, length(q) - j + 1)] = -T(j) / 4
            b[j][min(j, length(q))] = T(4 - j)
        end
        q[end] = T(2)
        v[1][end] = -T(5)
        b[3][cld(length(q), 2)] = -T(7)
        x, y, z = map(device, v), map(device, b), device(q)
        @test K._cx_maxima(fft, x, y, z) === (speed = 5.0, field = 7.0, inverse_density = 2.0)
        fill!(x[1], -zero(T))
        fill!(y[3], zero(T))
        @test K._cx_maxima(fft, x, y, z) === (speed = 0.75, field = 3.0, inverse_density = 2.0)
        fill!(x[1], T(NaN))
        @test !isfinite(K._cx_maxima(fft, x, y, z).inverse_density)
        fill!(x[1], zero(T))
        q[1] = zero(T)
        copyto!(z, q)
        @test !isfinite(K._cx_maxima(fft, x, y, z).inverse_density)
    end
end
