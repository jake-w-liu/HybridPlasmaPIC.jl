module CUDAFloat32YeeTests

using HybridPlasmaPIC, LinearAlgebra, Serialization, Test
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() ||
    error("The Float32 Yee suite requires a physical NVIDIA GPU and cuFFT")
CUDA.allowscalar(false)

const Q = Rational{BigInt}
const snap = cuda_yee_em_host_snapshot
const diagnostics = cuda_yee_em_host_diagnostics
const shapes = (CIC(), TSC(), PCS())
device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)

function particles(x, v = (0, 0, 0); q = 1, m = 1, weight = 1)
    p = ParticleSet{1,Float32}(length(x); q, m)
    only(p.x) .= x
    for d = 1:3
        p.v[d] .= v[d]
    end
    p.weight .= weight
    return ParticleSet{1,Float32}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
end

# Sum every periodic image in the support, including repeated slots on
# two-cell rings. Integrate each piece with two Gauss nodes.
function cloud(shape, s, n, face)
    if shape isa CIC && face
        return Float64.(mod(floor(Int, s), n) .== (0:(n-1)))
    end
    function value(a)
        (shape isa CIC || shape isa TSC && face) && return max(0, 1 - a)
        if shape isa TSC || face
            return a <= 0.5 ? 0.75 - a^2 : max(0, 1.5 - a)^2 / 2
        end
        return a <= 1 ? 2 / 3 - a^2 + a^3 / 2 : max(0, 2 - a)^3 / 6
    end
    center = s - (face ? 0.5 : 0.0)
    return [sum(value(abs(i + j * n - center)) for j = -2:2) for i = 0:(n-1)]
end

function path_mean(shape, s, travel, n, face)
    iszero(travel) && return cloud(shape, s, n, face)
    cuts = [0.0, 1.0]
    for i = -1:(n+1)
        t = (i + (shape isa TSC ? 0.5 : 0) - s) / travel
        0 < t < 1 && push!(cuts, t)
    end
    sort!(cuts)
    out = zeros(n)
    for (a, b) in zip(cuts, cuts[2:end]), sign in (-1, 1)
        t = (a + b) / 2 + sign * (b - a) / (2sqrt(3))
        out .+= (b - a) / 2 .* cloud(shape, s + t * travel, n, face)
    end
    return out
end

# Solve the Cayley rotation as a three-component system independently of
# the native staged cross products.
function kick(shape, s, n, u, E, B, a)
    e = [dot(E[d], cloud(shape, s, n, d == 1)) for d = 1:3]
    t = [a * dot(B[d], cloud(shape, s, n, d != 1)) for d = 1:3]
    skew = [0.0 t[3] -t[2]; -t[3] 0.0 t[1]; t[2] -t[1] 0.0]
    return (I - skew) \ ((I + skew) * (u + a .* e)) + a .* e
end

@testset "Float32 represented paths, $n cells, $shape, $proof" for n in (2, 8),
    shape in shapes,
    proof in (:batch, :particle)

    L, dx, h, c = n / 2, 0.5, 0.125, 2.0
    x = Float32[0.02, L-0.02, 0.23, L-0.23]
    v = (Float32[-0.5, 0.5, 0.4, -0.4], Float32[0.57, -0.59, 0.61, 0.56], fill(0.125f0, 4))
    w = Float32[0.125, 0.0625, 0.25, 0.125]
    E0 = (zeros(Float32, n), Float32.(sin.(1:n) ./ 8), Float32.(cos.(1:n) ./ 16))
    B0 = (fill(0.125f0, n), Float32.(cos.(1:n) ./ 8), Float32.(sin.(1:n) ./ 16))
    ps = particles(x, v; q = -1, weight = w)
    st = cuda_yee_em_stepper(
        (n,),
        (Float32(L),),
        ps;
        dt = h,
        c,
        E = map(device, E0),
        B = map(device, B0),
        background_charge = sum(w) / L,
        shape,
        boris_certificate = proof,
    )
    @test init!(st, ps) === st
    seed = snap(st)
    s0 = Float64.(x) ./ dx
    rho(s) = sum(w) / L .- sum(w[i] / dx .* cloud(shape, s[i], n, false) for i in eachindex(s))
    prefix = dx .* cumsum(rho(s0))
    E = (prefix .- sum(prefix) / n, Float64.(E0[2]), Float64.(E0[3]))
    B = map(a -> Float64.(a), B0)
    @test seed.fields.rho ≈ rho(s0) atol = 2eps(Float32) rtol = 0
    @test seed.fields.E[1] ≈ E[1] atol = 2eps(Float32) rtol = 0
    @test all(iszero, only(seed.offsets))
    half = [kick(shape, s0[i], n, Float64[u[i] for u in v], E, B, -h / 4) for i in eachindex(x)]
    @test step!(st, ps, h) === st
    a = snap(st)
    @test a.time === Float32(h)
    @test all(leaf -> eltype(leaf) === Float32, (a.fields.E..., a.fields.B..., a.last_impulse...))
    @test a.fields.rho isa Vector{Float32}
    @test only(a.species).weight == w
    @test only(a.previous_position) == x
    @test only(a.previous_velocity) == v
    x1 = Float64.(only(only(a.species).x))
    @test x1 ≈ mod.(Float64.(x) .+ h .* first.(half), L) atol = 3eps(Float32) rtol = 0
    @test a.fields.rho ≈ rho(x1 ./ dx) atol = 2eps(Float32) rtol = 0
    # Continuity uses the new stored endpoint, including its final rounding.
    travel = mod.(x1 ./ dx .- s0 .+ n / 2, n) .- n / 2
    impulse = ntuple(3) do d
        sum(
            -w[i] * (d == 1 ? travel[i] : h * half[i][d] / dx) .*
            path_mean(shape, s0[i], travel[i], n, d == 1) for i in eachindex(x)
        )
    end
    forward(z) = (circshift(z, -1) .- z) ./ dx
    backward(z) = (z .- circshift(z, 1)) ./ dx
    mag(e, b) = (b[1], b[2] + h / 2 .* forward(e[3]), b[3] - h / 2 .* forward(e[2]))
    b = mag(E, B)
    new = (
        E[1] - impulse[1],
        E[2] - c^2 * h .* backward(b[3]) - impulse[2],
        E[3] + c^2 * h .* backward(b[2]) - impulse[3],
    )
    final = mag(new, b)
    u = [kick(shape, x1[i] / dx, n, half[i], new, final, -h / 4) for i in eachindex(x)]
    for d = 1:3
        @test only(a.species).v[d] ≈ [r[d] for r in u] atol = 4eps(Float32) rtol = 0
        @test a.last_impulse[d] ≈ impulse[d] atol = eps(Float32) / 4 rtol = 0
        @test a.fields.E[d] ≈ new[d] atol = 3eps(Float32) rtol = 0
        @test a.fields.B[d] ≈ final[d] atol = 3eps(Float32) rtol = 0
    end
    r = diagnostics(st)
    @test r.last_charge_continuity_error < eps(Float32)
    @test r.projected_gauss_error < 2eps(Float32)
    @test r.last_longitudinal_ampere_error < eps(Float32)
    work =
        Q(dx) / 2 * sum(
            Q(a.last_impulse[d][i]) * (Q(a.previous.E[d][i]) + Q(a.fields.E[d][i])) for i = 1:n,
            d = 1:3
        )
    @test r.last_source_work == work
    @test r.last_field_work_residual + r.last_particle_work_residual == r.last_total_energy_change
end

@testset "Stored Float32 plasma frequency and refinement" begin
    errors = Float64[]
    for count in (4, 8, 16)
        h = 1.0f0 / count
        n = 8
        p = particles(Float32.(0:(n-1)); q = -1)
        E = (zeros(Float32, n), fill(0.25f0, n), fill(-0.125f0, n))
        st = init!(
            cuda_yee_em_stepper(
                (n,),
                (Float32(n),),
                p;
                dt = h,
                background_charge = 1,
                E = map(device, E),
                boris_certificate = :particle,
            ),
        )
        for _ = 1:count
            step!(st)
        end
        a = snap(st)
        phase = count * 2asin(Float64(h) / 2)
        for d = 2:3
            @test maximum(abs, a.fields.E[d] .- cos(phase) .* E[d]) <= 4eps(Float32)
            response = -sqrt(1 - Float64(h)^2 / 4) * sin(phase)
            @test maximum(abs, only(a.species).v[d] .- response .* E[d]) <= 4eps(Float32)
        end
        @test all(iszero, a.fields.rho)
        @test iszero(diagnostics(st).projected_gauss_error)
        push!(errors, abs(4 * Float64(a.fields.E[2][1]) - cos(1.0)))
    end
    @test all(r -> 3.8 < r < 4.2, errors[1:2] ./ errors[2:3])
end

@testset "Float32 staggered vacuum dispersion within the coupled state" begin
    n, steps, h = 32, 17, 0.25f0
    wave = Float32[sinpi(4i / n) for i = 0:(n-1)]
    E = (zeros(Float32, n), wave, -wave)
    st = init!(
        cuda_yee_em_stepper((n,), (Float32(n),), particles(Float32[]); dt = h, E = map(device, E)),
    )
    for _ = 1:steps
        step!(st)
    end
    a = snap(st)
    phase = steps * 2asin(Float64(h) * sinpi(2 / n))
    for d = 2:3
        @test maximum(abs, a.fields.E[d] .- cos(phase) .* E[d]) <= 8eps(Float32)
    end
    @test iszero(diagnostics(st).last_source_work)
end

function restart_model(shape, proof, subcycles, correction; empty = false)
    p = particles(empty ? Float32[] : Float32[1.125], (0.75, 0.05, -0.035); weight = 0.25)
    return cuda_yee_em_stepper(
        (8,),
        (8.0f0,),
        p;
        dt = 0.125,
        background_charge = -1 / 32,
        mean_electric_x = 0.25,
        shape,
        subcycles,
        current_correction = correction,
        boris_certificate = proof,
    )
end

@testset "Float32 replay $shape $proof $subcycles $correction" for (j, shape) in enumerate(shapes),
    proof in (:batch, :particle),
    subcycles in (1, 2),
    correction in (:none, :longitudinal)

    create(; empty = false) = restart_model(shape, proof, subcycles, correction; empty)
    state = init!(create())
    mktempdir() do dir
        raw, arc = joinpath(dir, "state"), joinpath(dir, "archive")
        for k = 0:2
            saved = snap(state)
            @test saved.step == k
            @test saved.schema ==
                  48 +
                  j +
                  3 * (subcycles > 1) +
                  12 * (correction === :longitudinal) +
                  24 * (proof === :particle)
            @test only(saved.offsets) isa Vector{Float64}
            @test only(saved.previous_offsets) isa Vector{Float64}
            r = diagnostics(state)
            @test r.projected_gauss_error < 2eps(Float32)
            @test r.last_charge_continuity_error < 2eps(Float32)
            if correction === :longitudinal
                @test r.last_corrected_continuity_error < eps(Float32)
                @test r.last_max_mean_current_change < eps(Float32)
            end
            if subcycles > 1
                @test r.last_fine_steps == (k == 0 ? 0 : subcycles)
                @test r.last_source_work == r.last_fine_source_work
            end
            save_checkpoint(raw, state)
            archive_run(arc, state; rng_seed = 11)
            expected = snap(step!(state))
            for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
                other = create(; empty = true)
                @test restore!(other, path) === other
                @test isequal(snap(other), saved)
                @test isequal(snap(step!(other)), expected)
            end
        end
    end
end

@testset "Float32 sub-ulp transport and seam carry, $subcycles stages" for subcycles in (1, 2, 3)
    p = particles([1, 0], ([0x1p-23, -ldexp(1.0, -22)], 0, 0); q = 0)
    st = init!(cuda_yee_em_stepper((4,), (4.0f0,), p; dt = subcycles / 8, subcycles))
    mktempdir() do dir
        raw = joinpath(dir, "raw")
        for k = 1:9
            a = snap(step!(st))
            for (i, z) in enumerate((1 + k * subcycles * 0x1p-26, 4 - k * subcycles * 0x1p-25))
                rounded = Float32(z)
                @test only(only(a.species).x)[i] == (rounded == 4 ? 0 : rounded)
                @test only(a.offsets)[i] == z - rounded
            end
            save_checkpoint(raw, st)
            @test isequal(snap(load_checkpoint!(st, raw)), a)
        end
    end
end

@testset "Float32 phase, charge, offsets and file integrity" begin
    state = init!(restart_model(PCS(), :particle, 2, :longitudinal))
    saved = snap(step!(state))
    @test step!(state, 0) === state
    @test isequal(snap(state), saved)
    @test_throws ArgumentError step!(state, nextfloat(state.dt))
    @test_throws ArgumentError step!(state, 0x1p-151)
    state.time = 1.0f0
    @test_throws ArgumentError step!(state)
    state.time = saved.time
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, state)
        archive_run(arc, state; rng_seed = 3)
        originals = read(raw), read(arc)
        original = only(saved.offsets)
        low = only(state.offsets.accepted)
        altered = [iszero(only(original)) ? 0x1p-35 : 0.0]
        copyto!(low, altered)
        @test_throws "displacement replay" save_checkpoint(raw, state)
        @test_throws "displacement replay" archive_run(arc, state; rng_seed = 3)
        @test (read(raw), read(arc)) == originals
        copyto!(low, original)
        @test isequal(snap(state), saved)
        meta = load_run(arc).meta
        for edit! in (
            b -> (only(b.offsets)[1] = only(altered)),
            b -> (only(b.previous_offsets)[1] = 0x1p-35),
            b -> (only(b.previous_position)[1] += 0.125f0),
            b -> (b.fields.rho[1] += 0.25f0),
            b -> (b.subcycle_history.fields[1].rho[1] += 0.25f0),
            b -> (b.raw_longitudinal[1][1] += 0.125f0),
            b -> (only(b.species).weight[1] *= 2),
        )
            bad = deepcopy(saved)
            edit!(bad)
            serialize(raw, bad)
            save_run(arc, bad, meta)
            for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
                @test_throws ArgumentError restore!(state, path)
                @test isequal(snap(state), saved)
            end
        end
    end
    @test step!(state) === state
end

@testset "Float32 signed charge, native range and late rollback" begin
    x = Float32[0, 1, 2, 3]
    negative = particles(x; q = -1, weight = 0x1p25)
    positive = particles(repeat(x; inner = 2); weight = repeat([1, 0x1p25], 4))
    st = init!(cuda_yee_em_stepper((4,), (4.0f0,), [negative, positive]; dt = 1 / 8))
    @test snap(st).fields.rho == ones(Float32, 4)
    mktempdir() do dir
        path = joinpath(dir, "raw")
        save_checkpoint(path, st)
        @test snap(load_checkpoint!(st, path)).fields.rho == ones(Float32, 4)
    end

    @test_throws ArgumentError cuda_yee_em_stepper((4,), (4.0,), positive; dt = 0.25)
    @test_throws ArgumentError cuda_yee_em_stepper(
        (4,),
        (4.0f0,),
        positive;
        dt = 0.25,
        relativistic = true,
    )
    tiny = particles([0]; q = 0x1p-100, weight = 0x1p-90)
    underflow = cuda_yee_em_stepper((4,), (4.0f0,), tiny; dt = 0.25)
    @test_throws "represented charge" init!(underflow)
    @test !underflow.initialized
    p = particles([0, 2, 4, 6]; weight = 0x1p31)
    lost = cuda_yee_em_stepper(
        (8,),
        (8.0f0,),
        p;
        dt = 1 / 32,
        background_charge = -ldexp(1.0, 30),
        mean_electric_x = 1,
    )
    @test_throws "initial mean Ex" init!(lost)
    @test !lost.initialized

    # Exact physical CFL passes, independently rounded Yee factors do not.
    dx, c, h = 1.2f0, 1.0043f0, 1.1948621f0
    @test Q(h) * Q(c) < Q(dx)
    @test 2Q(Float32(Q(h) / (2Q(dx)))) * Q(Float32(Q(h) * Q(c)^2 / Q(dx))) > 1
    @test_throws "strict Yee stability bound" cuda_yee_em_stepper(
        (4,),
        (4dx,),
        particles(Float32[]);
        dt = h,
        c,
    )

    # The first drift advances 7/16 of a cell. The second exceeds half a cell.
    accelerated = particles([0.5], (1.5, 0, 0); weight = 0)
    candidate = init!(
        cuda_yee_em_stepper(
            (8,),
            (4.0f0,),
            accelerated;
            dt = 0.25,
            subcycles = 2,
            mean_electric_x = 4,
        ),
    )
    before = snap(candidate)
    @test_throws "drift and trajectory impulse rejected category 4" step!(candidate)
    @test isequal(snap(candidate), before)
    @test step!(candidate, 0) === candidate
end

@testset "Float32 overflow midpoint in the particle certificate" for sign in (-1, 1)
    for field in (prevfloat(Float32(0x1p104)), Float32(0x1p104))
        p = particles([0], (0, sign * floatmax(Float32), 0); weight = 0)
        E = map(device, (zeros(Float32, 4), fill(sign * field, 4), zeros(Float32, 4)))
        st = init!(cuda_yee_em_stepper((4,), (8.0f0,), p; dt = 1, E, boris_certificate = :particle))
        seed = snap(st)
        if field < 0x1p104
            @test step!(st) === st
            @test only(only(snap(st).species).v[2]) == sign * floatmax(Float32)
        else
            @test_throws ArgumentError step!(st)
            @test isequal(snap(st), seed)
        end
    end
end

# Compare the accepted native kicks against an exact rational rotation.
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
function certificate_kernel!(rows, results, accepted)
    i = X._ch_index()
    if i <= length(rows)
        @inbounds v, e, b, q, m, half = rows[i]
        out, ok = X._cye_local_kick(v, e, b, q, m, half)
        @inbounds results[i], accepted[i] = out, ok
    end
    return nothing
end

function marker(i)
    # Include very small magnetic products and a rotation that cannot
    # represent its native denominator. The first two groups are ordinary.
    a = ldexp(1.0f0, mod(47i, 151) - 75)
    q = Float32(1 + mod(i, 23) / 128) * (isodd(i) ? -1 : 1)
    m = Float32(1 + mod(i, 19) / 256)
    half = Float32(1 / (8 + mod(i, 127)))
    v = (a, -a / 2, a * Float32(mod(i, 13) / 7))
    e = (-a / 8, a * Float32(mod(i, 17) / 3), a / 16)
    b = Float32((0.125, -0.25, 0x1p-90, 0x1p90)[1+mod(i, 4)])
    return v, e, (b, b / 2, -b / 4), q, m, half
end

@testset "Four Float32 ulps against the exact rotation" begin
    n = 513
    data = marker.(1:n)
    input = device(data)
    results = CUDA.CuArray{NTuple{3,Float32},1,CUDA.DeviceMemory}(undef, n)
    flags = CUDA.CuArray{Bool,1,CUDA.DeviceMemory}(undef, n)
    CUDA.@cuda fastmath = false threads = 256 blocks = cld(n, 256) certificate_kernel!(
        input,
        results,
        flags,
    )
    rows, ok = Array(results), Array(flags)
    @test count(ok) >= n ÷ 2
    @test !any(ok[3:4:end])
    @test any(ok[2:4:end])
    for i in eachindex(rows)
        ok[i] || continue
        v, e, b, q, m, h = data[i]
        a = Q(q) * Q(h) / (2Q(m))
        t, delta = a .* Q.(collect(b)), a .* Q.(collect(e))
        velocity = Q.(collect(v))
        u = velocity + delta
        t2 = dot(t, t)
        exact = delta + ((1 - t2) .* u + 2 .* cross(u, t) + 2dot(u, t) .* t) ./ (1 + t2)
        scale2 = max(dot(velocity, velocity), dot(delta, delta))
        k = ndigits(numerator(scale2); base = 2) - ndigits(denominator(scale2); base = 2)
        k -= scale2 < Q(2)^k
        ulp = Q(2)^(max(-126, fld(k, 2)) - 23)
        @test maximum(abs, Q.(collect(rows[i])) - exact) <= 4ulp
    end
end

@testset "Float32 scalar conversion, scratch aliasing and hidden tiny charges" begin
    p = particles([0]; q = 0x1p-100, weight = 0)
    h = Q(1) / 8 + Q(2)^(-27) + Q(2)^(-100)
    st = init!(cuda_yee_em_stepper((4,), (4.0f0,), p; dt = h))
    @test st.dt === nextfloat(0.125f0)
    @test_throws ArgumentError cuda_yee_em_stepper((4,), (4.0f0,), p; dt = 1 / 8, subcycles = 3)
    seed = snap(st)
    mktempdir() do dir
        bad = deepcopy(seed)
        only(bad.species).weight[1] = Float32(0x1p-90)
        path = joinpath(dir, "state")
        serialize(path, bad)
        @test_throws "charge replay" load_checkpoint!(st, path)
        @test isequal(snap(st), seed)
    end
    ctx, stream = CUDA.context(), CUDA.stream()
    scratch = only(st.offsets.odd)
    st.offsets.odd[1] = only(st.offsets.accepted)
    @test_throws "storage roles overlap" step!(st)
    @test CUDA.context() == ctx && CUDA.stream() == stream
    st.offsets.odd[1] = scratch
    @test isequal(snap(st), seed)
    @test step!(st, h) === st
end

end # module
