using HybridPlasmaPIC, LinearAlgebra, Test
using Serialization: serialize
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() ||
    error("The Yee electromagnetic suite requires an NVIDIA GPU and cuFFT")
CUDA.allowscalar(false)

const N, L, C, DT = 8, 4.0, 2.0, 0.125
const DX = L / N
const W = [0.125, 0.0625, 0.25, 0.125]
const X = [0.02, 3.98, 1.23, 2.05]
const V = ([-0.5, 0.5, 0.4, -0.2], [0.3, -0.2, 0.1, 0.25], [0.125, 0.3, -0.1, -0.125])
# Keep the native nonrelativistic batch within one velocity exponent.
const V_NATIVE = (V[1], [0.57, -0.59, 0.61, 0.56], V[3])
const E0 = (zeros(N), sin.(1:N) ./ 8, cos.(1:N) ./ 16)
const B0 = (fill(0.125, N), cos.(1:N) ./ 8, sin.(1:N) ./ 16)
device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function population(x, v; q = -1, m = 1, weight = W)
    ps = ParticleSet{1,Float64}(length(x); q, m)
    ps.x[1] .= x
    for d = 1:3
        ps.v[d] .= v[d]
    end
    ps.weight .= weight
    return ParticleSet{1,Float64}(
        map(device, ps.x),
        map(device, ps.v),
        device(ps.weight),
        device(ps.id),
        device(ps.tag),
        ps.q,
        ps.m,
    )
end
snapshot(st) = cuda_yee_em_host_snapshot(st)

@testset "A Nyquist charge cannot erase a prescribed Ex" begin
    function seed(amp, mean)
        p = population(
            collect(0.0:2.0:6.0),
            ntuple(_ -> zeros(4), 3);
            q = 1,
            m = 0x1p64,
            weight = fill(2amp, 4),
        )
        cuda_yee_em_stepper(
            (8,),
            (8.0,),
            p;
            dt = 1 / 32,
            background_charge = -amp,
            mean_electric_x = mean,
        )
    end
    for bias in (-1.0, 1.0)
        st = seed(0x1p60, bias)
        @test_throws "initial mean Ex" init!(st)
        @test !st.initialized
        valid = snapshot(init!(seed(0x1p20, bias)))
        @test sum(BigFloat, valid.fields.E[1]) == 8bias
        before = snapshot(init!(seed(0x1p60, 0.0)))
        forged = (; before..., configuration = (; before.configuration..., mean_electric_x = bias))
        mktempdir() do dir
            path = joinpath(dir, "raw")
            serialize(path, forged)
            @test_throws "initial mean Ex" load_checkpoint!(st, path)
            @test !st.initialized
        end
    end
end

diagnose(st) = cuda_yee_em_host_diagnostics(st)
function periodic(shape, relativistic; velocity = V, options...)
    return init!(
        cuda_yee_em_stepper(
            (N,),
            (L,),
            population(X, velocity);
            c = C,
            dt = DT,
            shape,
            relativistic,
            E = map(device, E0),
            B = map(device, B0),
            background_charge = sum(W) / L,
            options...,
        ),
    )
end

@testset "Represented Maxwell stability with one or more intervals" begin
    dx, c, h = 1.2, 1.003, 1.1964107676969093
    Q = Rational{BigInt}
    a = Float64(Q(h) / (2Q(dx)))
    b = Float64(Q(h) * Q(c)^2 / Q(dx))
    @test Q(h) * Q(c) < Q(dx)
    @test 2Q(a) * Q(b) > 1
    for subcycles in (1, 2)
        build(δ) = cuda_yee_em_stepper(
            (4,),
            (4dx,),
            population(Float64[], ntuple(_ -> Float64[], 3); weight = Float64[]);
            dt = subcycles * δ,
            c,
            subcycles,
            B = map(device, (zeros(4), zeros(4), [1.0, -1.0, 1.0, -1.0])),
        )
        @test_throws "strict Yee stability bound" build(h)
        st = step!(init!(build(prevfloat(h))))
        cfg = st.configuration
        @test 2Q(cfg.magnetic_factor) * Q(cfg.electric_factor) < 1
        @test snapshot(st).step == 1
    end
end

# Independent cardinal basis on nodes and faces. Split at every chart
# boundary and integrate each polynomial by two-point Gauss quadrature.
function basis(shape, x, face)
    s = x / DX
    if shape isa CIC && face
        return Float64.(mod(floor(Int, s), N) .== (0:(N-1)))
    end
    center = s - (face ? 0.5 : 0.0)
    r = abs.(mod.((0:(N-1)) .- center .+ N / 2, N) .- N / 2)
    (shape isa CIC || shape isa TSC && face) && return max.(0, 1 .- r)
    if shape isa TSC || face
        return [a <= 0.5 ? 0.75 - a^2 : max(0, 1.5 - a)^2 / 2 for a in r]
    end
    return [a <= 1 ? 2 / 3 - a^2 + a^3 / 2 : max(0, 2 - a)^3 / 6 for a in r]
end
function average(shape, x, travel, face)
    travel == 0 && return basis(shape, x, face)
    cuts = [0.0, 1.0]
    for k = -1:(N+1)
        t = ((k + (shape isa TSC ? 0.5 : 0)) * DX - x) / travel
        0 < t < 1 && push!(cuts, t)
    end
    sort!(cuts)
    total = zeros(N)
    for (a, b) in zip(cuts, cuts[2:end]), sign in (-1, 1)
        t = (a + b) / 2 + sign * (b - a) / (2sqrt(3))
        total .+= ((b - a) / 2) .* basis(shape, x + t * travel, face)
    end
    return total
end
density(shape, x) = sum(W) / L .- sum(W[p] / DX .* basis(shape, x[p], false) for p in eachindex(W))
function kick(shape, relativistic, x, v, E, B)
    e = [sum(E[d] .* basis(shape, x, d == 1)) for d = 1:3]
    b = [sum(B[d] .* basis(shape, x, d != 1)) for d = 1:3]
    gamma(u) = relativistic ? sqrt(1 + sum(abs2, u) / C^2) : 1.0
    momentum = relativistic ? v ./ sqrt(1 - sum(abs2, v) / C^2) : v
    minus = momentum - DT / 4 .* e
    t = -DT / (4gamma(minus)) .* b
    prime = minus + cross(minus, t)
    plus = minus + cross(prime, 2 .* t ./ (1 + sum(abs2, t)))
    final = plus - DT / 4 .* e
    return final ./ gamma(final)
end
forward(a) = (circshift(a, -1) .- a) ./ DX
backward(a) = (a .- circshift(a, 1)) ./ DX
magnetic(E, B) = (B[1], B[2] + DT / 2 .* forward(E[3]), B[3] - DT / 2 .* forward(E[2]))

@testset "Periodic trajectories and staggered Maxwell, $shape, relativistic=$rel, $proof" for shape in
                                                                                              (
        CIC(),
        TSC(),
        PCS(),
    ),
    (rel, proof) in ((false, :batch), (true, :batch), (false, :particle))

    velocity = rel || proof === :particle ? V : V_NATIVE
    st = periodic(shape, rel; velocity, boris_certificate = proof)
    rho = density(shape, X)
    prefix = cumsum(rho) .* DX
    E = (prefix .- sum(prefix) / N, E0[2], E0[3])
    @test snapshot(st).fields.E[1] ≈ E[1] atol = 2e-15
    v = [kick(shape, rel, X[p], [u[p] for u in velocity], E, B0) for p in eachindex(X)]
    travel = [DT * u[1] for u in v]
    x = mod.(X .+ travel, L)
    I = ntuple(3) do d
        sum(-W[p] * DT / DX * v[p][d] .* average(shape, X[p], travel[p], d == 1) for p in eachindex(W))
    end
    half = magnetic(E, B0)
    new = (
        E[1] - I[1],
        E[2] - I[2] - C^2 * DT .* backward(half[3]),
        E[3] - I[3] + C^2 * DT .* backward(half[2]),
    )
    B = magnetic(new, half)
    u = [kick(shape, rel, x[p], v[p], new, B) for p in eachindex(x)]
    @test step!(st) === st
    a = snapshot(st)
    @test only(a.species[1].x) ≈ x atol = 2e-13
    @test a.fields.rho ≈ density(shape, x) atol = 2e-13
    for d = 1:3
        @test a.species[1].v[d] ≈ [r[d] for r in u] atol = 2e-13
        @test a.last_impulse[d] ≈ I[d] atol = 2e-13
        @test a.fields.E[d] ≈ new[d] atol = 2e-13
        @test a.fields.B[d] ≈ B[d] atol = 2e-13
    end
    r = diagnose(st)
    @test r.last_charge_continuity_error < 1e-14
    @test r.projected_gauss_error < 1e-14
    @test r.last_field_work_residual + r.last_particle_work_residual == r.last_total_energy_change
    @test r.last_source_work ≈ DX / 2 * sum(dot(I[d], E[d] + new[d]) for d = 1:3) atol = 1e-14
end

include("support/cuda_yee_certificate.jl")
include("support/cuda_yee_charge_replay.jl")

@testset "Relativistic subcycles, longitudinal correction and restart" begin
    build() = periodic(PCS(), true; subcycles = 2, current_correction = :longitudinal)
    st = build()
    step!(st)
    a = snapshot(st)
    @test a.schema == 24
    r = diagnose(st)
    @test r.relativistic && r.last_fine_steps == 2 && r.fine_dt == DT / 2
    @test r.last_corrected_continuity_error < 1e-14
    @test r.last_max_mean_current_change < 1e-14
    @test r.last_max_face_correction > 0
    @test r.last_source_work == r.last_fine_source_work
    mktempdir() do dir
        raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(archive, st; rng_seed = 3)
        step!(st)
        next = snapshot(st)
        for (read!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
            target = build()
            read!(target, path)
            @test isequal(snapshot(target), a)
            step!(target)
            continued = snapshot(target)
            for d = 1:3
                @test continued.fields.E[d] ≈ next.fields.E[d] atol = 2e-13
                @test continued.species[1].v[d] ≈ next.species[1].v[d] atol = 2e-13
            end
        end
        for edit! in
            (b -> b.raw_longitudinal[1][1] += 0.25, b -> b.previous_position[1][1] += 0.125)
            bad = deepcopy(a)
            edit!(bad)
            serialize(raw, bad)
            @test_throws ArgumentError load_checkpoint!(st, raw)
            @test isequal(snapshot(st), next)
        end
    end
end

@testset "Failed Boris admission and late fine drift leave the outer state intact" begin
    mixed = periodic(CIC(), false)
    before = snapshot(mixed)
    @test_throws "Boris half kick needs unavailable native completion" step!(mixed)
    @test isequal(snapshot(mixed), before)

    # The first fine drift is 7/16 of a cell, the second 9/16.
    function accelerated(n)
        ps = population([0.5], (1.5, 0, 0); q = 1, weight = 0.0)
        init!(
            cuda_yee_em_stepper((N,), (L,), ps; dt = n * DT, subcycles = n, mean_electric_x = 4.0),
        )
    end
    first = accelerated(1)
    step!(first)
    @test snapshot(first).species[1].x[1] == [0.5 + DX * 7 / 16]
    failing = accelerated(2)
    seed = snapshot(failing)
    @test_throws "drift and trajectory impulse rejected category 4" step!(failing)
    @test isequal(snapshot(failing), seed)
end

function cavity()
    charged = population([1 / 32], (-0.5, 0.25, -0.125); weight = 0.25)
    neutral = population([0.0, L - DT], ([-1.0, 1.0], 0, 0); q = 0, m = 2, weight = 0.25)
    return cuda_yee_pec_em_stepper((N,), (L,), [charged, neutral]; dt = DT)
end

@testset "PEC charge at a round trip, immediate and terminal contacts" begin
    st = cavity()
    step!(st)
    a, r = snapshot(st), diagnose(st)
    @test r.contacts == (2, 1)
    @test r.wall_impulse == (-1.25, 1.0)
    @test r.wall_work == 0
    @test r.continuity_residual == r.gauss_residual == 0
    @test only(a.species[1].x) == [1 / 32]
    @test only(a.species[2].x) == [DT, L]
    @test a.species[2].v[1] == [1.0, -1.0]
    @test all(iszero, a.last_impulse[1])
    # Each transverse impulse sees mean fraction 1/32 of the first cell.
    for (d, speed) in ((2, 0.25), (3, -0.125))
        current = -DT * speed * 0.25 / DX
        @test a.last_impulse[d][1:2] == current .* [31 / 32, 1 / 32]
        @test a.fields.E[d][1] == a.fields.E[d][end] == 0
    end
    @test r.left_plate_charge + r.right_plate_charge == 0.25
    mktempdir() do dir
        raw = joinpath(dir, "raw")
        save_checkpoint(raw, st)
        restored = cavity()
        load_checkpoint!(restored, raw)
        @test isequal(snapshot(restored), a)
        step!(restored)
        step!(st)
        @test isequal(snapshot(restored), snapshot(st))
        bad = merge(a, (ledger = merge(a.ledger, (contacts = (1, 1),)),))
        serialize(raw, bad)
        @test_throws ArgumentError load_checkpoint!(st, raw)
        @test isequal(snapshot(restored), snapshot(st))
    end
end

@testset "PEC layer, prescribed current and exact device ledger" begin
    layer = (cells = ((2, 2),), peak_rate = ((1.0, 2.0),), profile = :quadratic)
    build() = cuda_yee_em_stepper(
        (N,),
        (L,);
        dt = DT,
        boundaries = (:pec,),
        conductive_layer = layer,
        prescribed_current = true,
    )
    st = build()
    j = zeros(N + 1)
    j[2] = 0.25
    source = (device(j), device(-j))
    step_maxwell!(st, DT; current_impulse = source)
    r = diagnose(st).conductive_layer
    @test r.last_source_work == -DX * 0.25^2
    @test r.last_loss > 0
    @test r.current_energy + r.total_loss + r.total_source_work - r.initial_energy ==
          r.total_vacuum_defect
    a = snapshot(st)
    j[1] = 1.0
    @test_throws ArgumentError step!(st; current_impulse = (device(j), device(-j)))
    @test isequal(snapshot(st), a)
    mktempdir() do dir
        archive = joinpath(dir, "archive")
        archive_run(archive, st; rng_seed = 1)
        other = build()
        load_archive!(other, archive)
        @test isequal(snapshot(other), a)
        step!(other)
        step!(st)
        @test isequal(snapshot(other), snapshot(st))
    end
end

function energetic_cavity(; relativistic = true, speed = -0.5)
    a = population([1 / 32], (speed, 0.25, -0.125); weight = 0.25)
    b = population([0.0, L - DT], ([-1.0, 1.0], 0, 0); q = 0, m = 2, weight = 0.25)
    return cuda_yee_pec_em_stepper((N,), (L,), [a, b]; dt = DT, c = C, relativistic)
end

function plate_reference(v, x, fields, factor)
    i = min(floor(Int, x / DX) + 1, N)
    f = x / DX - (i - 1)
    e = [fields.E[1][i], ((1 - f) * fields.E[d][i] + f * fields.E[d][i+1] for d = 2:3)...]
    b = [0.0, fields.B[1][i], fields.B[2][i]]
    g = 1 / sqrt(1 - dot(v, v) / C^2)
    minus = g .* v .+ (factor * DT / 4) .* e
    t = (factor * DT / (4sqrt(1 + dot(minus, minus) / C^2))) .* b
    # Solve the implicit magnetic rotation directly in proper velocity.
    skew = [0.0 t[3] -t[2]; -t[3] 0.0 t[1]; t[2] -t[1] 0.0]
    u = (I - skew) \ ((I + skew) * minus) + (factor * DT / 4) .* e
    return u ./ sqrt(1 + dot(u, u) / C^2)
end

@testset "Relativistic stationary PEC impulse, path currents and proper velocity" begin
    st = energetic_cavity()
    gamma(v) = 1 / sqrt(1 - dot(v, v) / C^2)
    v = [-0.5, 0.25, -0.125]
    a0 = snapshot(st)
    @test a0.schema == 2
    @test a0.ledger.kinetic ≈ C^2 * (0.25 * (gamma(v) - 1) + gamma([1.0, 0, 0]) - 1) atol = 2e-15
    a = snapshot(step!(st))
    r = diagnose(st)
    @test r.contacts == (2, 1)
    @test r.wall_impulse[1] ≈ -gamma(v) / 4 - gamma([1.0, 0, 0]) atol = 3e-15
    @test r.wall_impulse[2] ≈ gamma([1.0, 0, 0]) atol = 3e-15
    @test r.wall_work == 0.0
    @test r.gauss_residual == r.continuity_residual == 0.0
    @test a.species[2].v[1] == [1.0, -1.0]
    @test a.species[2].x[1] == [DT, L]
    @test only(a.species[1].x[1]) == 1 / 32
    @test all(iszero, a.last_impulse[1])
    for d = 2:3
        current = -DT * v[d] * 0.25 / DX
        @test a.last_impulse[d][1:2] == current .* [31 / 32, 1 / 32]
    end
    final = plate_reference([0.5, 0.25, -0.125], 1 / 32, a.fields, -1.0)
    @test collect(only.(a.species[1].v)) ≈ final atol = 3e-15
    @test r.kinetic ≈ C^2 * (0.25 * (gamma(final) - 1) + gamma([1.0, 0, 0]) - 1) atol = 3e-15
    @test r.particle_work_defect == r.kinetic - r.opening_kinetic - r.current_work
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 37)
        next = snapshot(step!(st))
        for (load!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            restored = energetic_cavity()
            @test load!(restored, path) === restored
            @test isequal(snapshot(restored), a)
            @test isequal(snapshot(step!(restored)), next)
            @test_throws ArgumentError load!(energetic_cavity(; relativistic = false), path)
        end
        for bad in (
            (; a..., schema = 1),
            (; a..., ledger = (; a.ledger..., wall_impulse = (-1.25, 1.0))),
            deepcopy(a),
        )
            bad.ledger == a.ledger && bad.schema == 2 && (bad.previous_motion[1].v[2][1] = C)
            serialize(raw, bad)
            @test_throws ArgumentError load_checkpoint!(st, raw)
            @test isequal(snapshot(st), next)
        end
    end
    @test_throws ArgumentError energetic_cavity(; speed = C)
    @test_throws ArgumentError energetic_cavity(; speed = prevfloat(C))
end

@testset "Relativistic cavity slow and near-light limits" for speed in (2.0^-36, C * (1 - 2.0^-28))
    p = population([L / 2], (speed, 0, 0); q = 0, weight = 1.0)
    st = cuda_yee_pec_em_stepper((N,), (L,), p; c = C, dt = DT, relativistic = true)
    expected = Float64(BigFloat(C)^2 * (1 / sqrt(1 - (BigFloat(speed) / C)^2) - 1))
    @test diagnose(st).kinetic ≈ expected rtol = 16eps()
    a = snapshot(step!(st))
    @test a.ledger.kinetic == a.ledger.opening_kinetic
    @test only(a.species[1].v[1]) == speed
end

@testset "Explicit resizing replays changed PEC marker counts" for rel in (false, true)
    mktempdir() do dir
        raw = joinpath(dir, "raw")
        arc = joinpath(dir, "archive")
        st = energetic_cavity(; relativistic = rel)
        a = snapshot(step!(st))
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 94)
        b = snapshot(step!(st))
        function blank()
            p = population(Float64[], (0, 0, 0); weight = 0.0)
            q = population([0.1, 0.2, 0.3], (0, 0, 0); q = 0, m = 2, weight = 0.25)
            return cuda_yee_pec_em_stepper((N,), (L,), [p, q]; dt = DT, c = C, relativistic = rel)
        end
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            dest = blank()
            save_checkpoint(joinpath(dir, "seed"), dest)
            owners = copy(dest.species)
            before = snapshot(dest)
            @test_throws ArgumentError restore!(dest, path)
            @test isequal(snapshot(dest), before)
            @test restore!(dest, owners, path; resize = true) === dest
            @test all(x -> x[1] === x[2], zip(owners, dest.species))
            @test isequal(snapshot(dest), a)
            @test isequal(snapshot(step!(dest)), b)
            @test_throws ArgumentError load_checkpoint!(dest, joinpath(dir, "seed"))
            load_checkpoint!(dest, joinpath(dir, "seed"); resize = true)
            @test isequal(snapshot(dest), before)
            @test isequal(snapshot(step!(dest)), snapshot(step!(blank())))
        end
        dest = blank()
        start = snapshot(dest)
        bad = deepcopy(a)
        bad.fields.E[1][1] += 0.125
        cfg = a.configuration
        for payload in (
            bad,
            (; a..., configuration = (; cfg..., counts = (typemax(Int), 2))),
            (; a..., configuration = (; cfg..., counts = (-1, 2))),
            (; a..., configuration = (; cfg..., counts = (0, 3))),
            (; a..., configuration = (; cfg..., counts = (1.0, 2.0))),
            (; a..., configuration = (; cfg..., left_electric = 1.0)),
        )
            serialize(raw, payload)
            @test_throws ArgumentError load_checkpoint!(dest, raw; resize = true)
            @test isequal(snapshot(dest), start)
        end
    end
end

@testset "Synchronized PEC macro and all fine contacts" for rel in (false, true), s in (2, 3, 4)
    build(count; empty = false) = cuda_yee_pec_em_stepper(
        (N,),
        (L,),
        [
            population(empty ? Float64[] : [1 / 32], (-0.5, 0.25, -0.125); weight = 0.25),
            population([0.0, L - DT], ([-1.0, 1.0], 0, 0); q = 0, m = 2, weight = 0.25),
        ];
        c = C,
        dt = count * DT,
        subcycles = count,
        relativistic = rel,
    )
    st = build(s)
    reference = build(1)
    @test maxwell_cfl(st) == DX / C
    opening = snapshot(st)
    @test opening.schema == (rel ? 4 : 3)
    @test opening.configuration.fine_dt == DT
    for macrostep = 1:2
        a = snapshot(step!(st))
        fine = [snapshot(step!(reference)) for _ = 1:s]
        b = last(fine)
        @test a.time == b.time == macrostep * s * DT && a.step == macrostep
        @test isequal(a.fields, b.fields)
        @test isequal(a.species, b.species)
        @test isequal(a.previous_fields, opening.fields)
        for d = 1:3
            @test isequal(a.last_impulse[d], foldl(+, (r.last_impulse[d] for r in fine)))
        end
        totals = map(f -> f.ledger, fine)
        for key in (:contacts, :wall_impulse, :current_work)
            @test getproperty(a.ledger, key) ==
                  foldl((a, b) -> a .+ b, (getproperty(r, key) for r in totals))
        end
        r = a.ledger
        @test r.opening_field_energy == opening.ledger.field_energy
        @test r.opening_kinetic == opening.ledger.kinetic
        @test r.field_energy == b.ledger.field_energy
        @test r.kinetic == b.ledger.kinetic
        @test r.field_work_defect == (r.field_energy - r.opening_field_energy) + r.current_work
        @test r.particle_work_defect == (r.kinetic - r.opening_kinetic) - r.current_work
        @test r.gauss_residual == maximum(t.gauss_residual for t in totals)
        @test r.continuity_residual <= 64eps() * 0.25
        opening = a
    end
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 99)
        target = snapshot(step!(st))
        for (load!, file) in ((load_checkpoint!, raw), (load_archive!, arc))
            to = build(s; empty = true)
            @test_throws ArgumentError load!(to, file)
            load!(to, file; resize = true)
            @test isequal(snapshot(to), opening)
            @test isequal(snapshot(step!(to)), target)
            @test_throws ArgumentError load!(build(1), file; resize = true)
        end
        bad = deepcopy(opening)
        bad.last_impulse[2][1] += 0.125
        serialize(raw, bad)
        @test_throws ArgumentError load_checkpoint!(st, raw; resize = true)
        @test isequal(snapshot(st), target)
    end
end

@testset "PEC multi-contact path, invalid schedules and late rejection" begin
    # Exactly one visit to each plate within the published interval.
    p = population([0.0], (-1.0, 0, 0); q = 0, weight = 0.5)
    for s in (true, 0, -1, 7, 1.0)
        @test_throws ArgumentError cuda_yee_pec_em_stepper(
            (N,),
            (L,),
            p;
            dt = DT,
            c = C,
            subcycles = s,
        )
    end
    st = cuda_yee_pec_em_stepper((N,), (L,), p; dt = L, c = C, subcycles = 32)
    a = snapshot(step!(st))
    @test a.ledger.contacts == (1, 1)
    @test a.ledger.wall_impulse == (-1.0, 1.0)
    @test only(a.species[1].x[1]) == L && only(a.species[1].v[1]) == -1.0
    @test a.ledger.wall_work == 0 && a.ledger.kinetic == a.ledger.opening_kinetic
    function accelerated(s)
        ps = population([0.5], (3.25, 0, 0); q = 1, weight = 0)
        cuda_yee_pec_em_stepper(
            (N,),
            (L,),
            ps;
            dt = s * DT,
            c = C,
            subcycles = s,
            left_electric = 4.0,
        )
    end
    first = accelerated(1)
    @test snapshot(step!(first)).species[1].x[1] == [0.9375]
    @test_throws ArgumentError step!(first)
    whole = accelerated(2)
    seed = snapshot(whole)
    for _ = 1:2
        @test_throws ArgumentError step!(whole)
        @test isequal(snapshot(whole), seed)
    end
end

@testset "PEC first error survives later populations and staged reductions" begin
    st = energetic_cavity()
    a = snapshot(st)
    ps = first(st.species)
    for (storage, original, value) in (
        (ps.v[2], a.species[1].v[2], [NaN]),
        (only(ps.x), only(a.species[1].x), [0.25]),
        (st.fields.E[2], a.fields.E[2], [1.0; zeros(N)]),
    )
        copyto!(storage, value)
        @test_throws ArgumentError step!(st)
        copyto!(storage, original)
        @test isequal(snapshot(st), a)
    end
    @test isequal(snapshot(step!(st)), snapshot(step!(energetic_cavity())))

    # A sheet of nonzero transverse field is locally flat. A zero-weight
    # tracer has a finite first kick, no drift and a closing speed whose
    # square overflows. The later neutral population is well behaved.
    ey = fill(6.0e153, N + 1)
    ey[1] = ey[end] = 0
    hot = population([2.0], (0, 0, 0); q = 32, weight = 0.0)
    cold = population([1.0], (0, 0, 0); q = 0, weight = 0.125)
    s = cuda_yee_pec_em_stepper((N,), (L,), [hot, cold]; dt = DT, c = C, E = (ey, zeros(N + 1)))
    before = snapshot(s)
    @test_throws "PEC PIC closing kick" step!(s)
    @test isequal(snapshot(s), before)
end

@testset "Rational Yee vacuum step and wave speed" begin
    a = 1 << 54
    r = (a - 1) // (a + 1)
    h = prevfloat(1.0)
    st = cuda_yee_em_stepper((5,), (10.0,); dt = r, c = r)
    @test st.configuration.dt === h && st.configuration.c === h
    @test step!(st; dt = r).time === h
    @test_throws ArgumentError step!(st; dt = 1)
    @test st.step == 1 && st.time === h
end

@testset "PEC layer writers replay the signed fields, driven = $driven" for driven in (false, true)
    j = zeros(N + 1)
    j[2] = 0.25
    st = cuda_yee_em_stepper(
        (N,),
        (L,);
        dt = DT,
        boundaries = (:pec,),
        conductive_layer = (cells = ((2, 2),), peak_rate = ((1.0, 2.0),)),
        prescribed_current = driven,
        E = (j, zeros(N + 1)),
    )
    step!(st; current_impulse = driven ? (device(-j), device(j)) : nothing)
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        for _ = 1:2
            saved = snapshot(st)
            save_checkpoint(raw, st)
            archive_run(arc, st; rng_seed = 4)
            original = read(raw), read(arc)
            # A sign change at one interior node leaves the energy ledger intact.
            bad = copy(saved.fields.E[1])
            @test !iszero(bad[2])
            bad[2] = -bad[2]
            copyto!(st.fields.E[1], bad)
            @test_throws "closing fields on replay" save_checkpoint(raw, st)
            @test_throws "closing fields on replay" archive_run(arc, st; rng_seed = 4)
            @test (read(raw), read(arc)) == original
            copyto!(st.fields.E[1], saved.fields.E[1])
            @test isequal(snapshot(st), saved)
            for (restore!, file) in ((load_checkpoint!, raw), (load_archive!, arc))
                @test isequal(snapshot(restore!(st, file)), saved)
            end
            @test step!(st) === st
        end
    end
end

@testset "Neutral PCS endpoints share the restart chart" begin
    function ballistic(x, v)
        p = population([x], (v, 0, 0); q = 0, weight = 1)
        return cuda_yee_em_stepper((8,), (0x1p33,), p; dt = 1 / 8, shape = PCS())
    end
    # x is normal, but x/dx is subnormal on this wide grid.
    tiny = 0x1p-1000
    @test issubnormal(tiny / 0x1p30)
    @test_throws "PCS chart" init!(ballistic(tiny, 0.0))
    st = init!(ballistic(0.0, 8tiny))
    before = snapshot(st)
    @test_throws "PCS chart" step!(st)
    @test isequal(snapshot(st), before)
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 4)
        original = read(raw), read(arc)
        x = only(only(st.species).x)
        copyto!(x, [tiny])
        @test_throws "PCS chart" save_checkpoint(raw, st)
        @test_throws "PCS chart" archive_run(arc, st; rng_seed = 4)
        @test (read(raw), read(arc)) == original
        copyto!(x, [0.0])
        @test isequal(snapshot(st), before)

        # The smallest normal fraction remains admissible and replayable.
        control = step!(init!(ballistic(0.0, 0x1p-989)))
        expected = snapshot(control)
        @test only(only(expected.species[1].x)) / 0x1p30 == floatmin(Float64)
        save_checkpoint(raw, control)
        @test isequal(snapshot(load_checkpoint!(st, raw)), expected)
    end
end

@testset "Single-step batch replay checks native Maxwell intermediates" begin
    p = population([1.0], (0.25, 0, 0); q = 0, weight = 1)
    st = step!(init!(cuda_yee_em_stepper((8,), (8.0,), p; dt = 1 / 8)))
    accepted = snapshot(st)
    # The difference is subnormal. Its half-curl product rounds to
    # zero, so both endpoints alone look like a stationary field.
    row = fill(floatmin(Float64), 8)
    row[1] = nextfloat(row[1])
    @test iszero(st.configuration.magnetic_factor * (row[2] - row[1]))
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 4)
        original = read(raw), read(arc)
        for f in (st.fields, st.previous)
            copyto!(f.E[2], row)
        end
        @test_throws "magnetic half step" save_checkpoint(raw, st)
        @test_throws "magnetic half step" archive_run(arc, st; rng_seed = 4)
        @test (read(raw), read(arc)) == original
        for f in (st.fields, st.previous)
            fill!(f.E[2], 0.0)
        end
        bad = deepcopy(accepted)
        bad.fields.E[2] .= bad.previous.E[2] .= row
        serialize(raw, bad)
        save_run(arc, bad, load_run(arc).meta)
        @test_throws "magnetic half step" load_checkpoint!(st, raw)
        @test_throws "magnetic half step" load_archive!(st, arc)
        @test isequal(snapshot(st), accepted)
        @test step!(st) === st
    end
end
