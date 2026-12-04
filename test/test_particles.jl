# Particle benchmarks: PUSH-001..004 (exact single-particle orbits),
# LOAD-001..002 (loading moments / quiet start), and particle boundaries.
# Oracles are closed-form (analytic orbits, analytic drifts) — never the mover.
# Interval (lo/hi) validation of loaders and boundaries is in test_interval_validation.jl.

using HybridPlasmaPIC, Test, LinearAlgebra, Random, Statistics

# Vector whose single axis starts at `first_index` (exercises one-based-axis checks).
struct OffsetParticleVector{T,V<:AbstractVector{T}} <: AbstractVector{T}
    data::V
    first_index::Int
end

Base.size(v::OffsetParticleVector) = size(v.data)
Base.axes(v::OffsetParticleVector) = (v.first_index:(v.first_index+length(v.data)-1),)
Base.IndexStyle(::Type{<:OffsetParticleVector}) = IndexLinear()
Base.getindex(v::OffsetParticleVector, i::Int) = v.data[i-v.first_index+1]
Base.setindex!(v::OffsetParticleVector, x, i::Int) = (v.data[i-v.first_index+1] = x)

@testset "ParticleSet construction validation" begin
    # D must be an Int (Int8(1) and :bad are not) in 1:3.
    for D in (0, 4, :bad, Int8(1))
        @test_throws ArgumentError ParticleSet{D,Float64}(1)
    end
    # (v, weight, id, tag, q, m) for N particles
    rest(N) = (ntuple(_ -> zeros(N), 3), ones(N), UInt64.(1:N), zeros(UInt32, N), 1.0, 1.0)
    @test_throws ArgumentError ParticleSet{Int8(1),Float64}((zeros(1),), rest(1)...)
    @test_throws ArgumentError ParticleSet{4,Float64}(ntuple(_ -> zeros(1), 4), rest(1)...)
    # custom arrays must use one-based axes
    x_bad = (OffsetParticleVector(zeros(3), -2),)
    @test_throws ArgumentError ParticleSet{1,Float64}(x_bad, rest(3)...)
    # velocity and weight axes are checked by separate calls from the position loop
    v_bad = ntuple(_ -> OffsetParticleVector(zeros(3), 0), 3)
    @test_throws ArgumentError ParticleSet{1,Float64}((zeros(3),), v_bad, rest(3)[2:end]...)
    weight_bad = OffsetParticleVector(ones(3), 4)
    r3 = rest(3)
    @test_throws ArgumentError ParticleSet{1,Float64}((zeros(3),), r3[1], weight_bad, r3[3:end]...)
end

# Run a single gyrating particle (q=m=1, so Ω_c = B0); return (speed series,
# accumulated signed phase, x series, y series).
function run_gyro(::Type{T}, dt, nsteps; vperp = 1.0, B0 = 1.0) where {T}
    ps = ParticleSet{2,T}(1)
    ps.x[1][1] = ps.x[2][1] = 0
    ps.v[1][1] = T(vperp)
    E = (zero(T), zero(T), zero(T))
    B = (zero(T), zero(T), T(B0))
    xs, ys, spd = (Vector{T}(undef, nsteps) for _ = 1:3)
    phase = 0.0
    prev = atan(ps.v[2][1], ps.v[1][1])
    for n = 1:nsteps
        push_uniform!(ps, E, B, dt)
        vx, vy, vz = ps.v[1][1], ps.v[2][1], ps.v[3][1]
        cur = atan(vy, vx)
        dphi = cur - prev
        phase += dphi - 2π * round(dphi / (2π))      # unwrap to (−π,π]
        prev = cur
        xs[n], ys[n] = ps.x[1][1], ps.x[2][1]
        spd[n] = sqrt(vx^2 + vy^2 + vz^2)
    end
    return spd, phase, xs, ys
end

@testset "PUSH-001 uniform B: gyration" begin
    dt, nsteps = 0.05, 2000                          # vperp = B0 = Ωc = 1
    spd, phase, xs, ys = run_gyro(Float64, dt, nsteps)
    @test maximum(abs.(spd .- 1.0)) < 1e-12           # pure rotation: constant speed
    @test abs(abs(phase) / (nsteps * dt) - 1.0) < 1e-3   # Boris ω error is O((Ωdt)²)
    # gyroradius ρ = vperp/Ωc = 1 (leapfrog radius ρ·√(1+(Ωdt/2)²))
    cx, cy = mean(xs), mean(ys)        # outside @. so the centres stay scalars
    r = mean(@. sqrt((xs - cx)^2 + (ys - cy)^2))
    @test abs(r - 1.0) < 5e-3
end

@testset "PUSH-004 timestep convergence order" begin
    # Phase error after Tphys = 20; slope of log(err) vs log(dt) between dt = 0.2 and 0.025.
    dts = (0.2, 0.025)
    errs = map(dts) do dt
        nsteps = round(Int, 20.0 / dt)
        abs(abs(run_gyro(Float64, dt, nsteps)[2]) - nsteps * dt)
    end
    p = (log(errs[2]) - log(errs[1])) / (log(dts[2]) - log(dts[1]))
    @test 1.8 < p < 2.2
end

# Push one 3D particle from the origin (v = vz0·ẑ) in B = ẑ and uniform E;
# return the particle and its mean velocity over the run.
function particles_test_push(E, vz0, dt, nsteps)
    ps = ParticleSet{3,Float64}(1)
    foreach(xd -> fill!(xd, 0.0), ps.x)
    ps.v[3][1] = vz0
    sum_v = zeros(3)
    for _ = 1:nsteps
        push_uniform!(ps, E, (0.0, 0.0, 1.0), dt)
        sum_v .+= getindex.(ps.v, 1)
    end
    return ps, sum_v ./ nsteps
end

@testset "PUSH-002 E×B drift" begin
    E0 = 0.1
    _, vd = particles_test_push((E0, 0.0, 0.0), 0.0, 0.02, 6000)   # ~19 gyroperiods
    # v_d = E×B/B² = (0, −E0/B0, 0)
    @test abs(vd[2] + E0) / E0 < 2e-2
    @test abs(vd[1]) < 2e-3
    @test abs(vd[3]) < 1e-12
end

@testset "PUSH-003 parallel E acceleration" begin
    dt, nsteps, E0, v0 = 0.05, 100, 0.3, 0.2
    ps, _ = particles_test_push((0.0, 0.0, E0), v0, dt, nsteps)
    @test abs(ps.v[3][1] - (v0 + ps.q / ps.m * E0 * dt * nsteps)) < 1e-12   # exact for E∥B
    @test abs(ps.v[1][1]) < 1e-12 && abs(ps.v[2][1]) < 1e-12
end

@testset "PUSH gathered fields match uniform fields" begin
    T = Float64
    N = 5
    dt = T(0.03)
    E0 = (T(0.2), T(-0.1), T(0.05))
    B0 = (T(0.03), T(0.04), T(0.2))
    ps_uniform = ParticleSet{2,T}(N; q = T(1.5), m = T(2.0))
    ps_uniform.x[1] .= T[0.1, 0.2, 0.3, 0.4, 0.5]
    ps_uniform.x[2] .= T[0.6, 0.7, 0.8, 0.9, 1.0]
    ps_uniform.v[1] .= T[0.2, -0.1, 0.4, -0.3, 0.5]
    ps_uniform.v[2] .= T[-0.4, 0.3, -0.2, 0.1, 0.0]
    ps_uniform.v[3] .= T[0.7, -0.6, 0.5, -0.4, 0.3]
    ps_gathered = deepcopy(ps_uniform)
    E = ntuple(c -> fill(E0[c], N), 3)
    B = ntuple(c -> fill(B0[c], N), 3)
    xold = map(copy, ps_gathered.x)
    xmid = ntuple(_ -> zeros(T, N), 2)
    push_uniform!(ps_uniform, E0, B0, dt)
    push_gathered!(ps_gathered, E, B, dt; xmid)
    for c = 1:3
        @test ps_gathered.v[c] ≈ ps_uniform.v[c] rtol = 1e-14 atol = 1e-14
    end
    for d = 1:2
        @test ps_gathered.x[d] ≈ ps_uniform.x[d] rtol = 1e-14 atol = 1e-14
        @test xmid[d] ≈ xold[d] .+ (dt / 2) .* ps_gathered.v[d] rtol = 1e-14 atol = 1e-14
    end
    mixed = ParticleSet{1,T}(2)
    mixed.x[1] .= 0
    E_mixed = (T[0.1, 0.2], view(T[0.3, 0.4, 0.5], 1:2), T[0.0, 0.0])
    B_mixed = (T[0.0, 0.0], T[0.0, 0.0], T[0.2, 0.2])
    @test push_gathered!(mixed, E_mixed, B_mixed, dt) === mixed
    @test_throws DimensionMismatch push_gathered!(ps_gathered, (E[1][1:4], E[2], E[3]), B, dt)
end

@testset "Gathered push checks indexing and midpoint writes before publication" begin
    ps = ParticleSet{1,Float64}(2)
    ps.x[1] .= [0.25, 0.75]
    ps.v[1] .= [1.0, 2.0]
    before = deepcopy(ps)
    E = (fill(0.25, 2), zeros(2), zeros(2))
    B = ntuple(_ -> zeros(2), 3)
    offset = OffsetParticleVector(zeros(2), 0)
    for (electric, midpoint) in (
        (Base.setindex(E, offset, 1), nothing),          # field not one-based
        (E, (offset,)),                                  # midpoint not one-based
        (E, (Base.Experimental.Const(zeros(2)),)),       # midpoint read-only
        (E, (1:2,)),                                     # midpoint is a range
    )
        @test_throws ArgumentError push_gathered!(ps, electric, B, 0.125; xmid = midpoint)
        @test (ps.x, ps.v) == (before.x, before.v)
    end
    # particle storage with inconsistent lengths is rejected by both pushers
    resize!(ps.x[1], 1)
    short_position = copy(ps.x[1])
    @test_throws ArgumentError push_uniform!(ps, (0.25, 0.0, 0.0), (0.0, 0.0, 0.0), 0.125)
    @test_throws ArgumentError push_gathered!(ps, E, B, 0.125)
    @test ps.x[1] == short_position && ps.v == before.v
end

@testset "pushers reject invalid inputs before mutation" begin
    B0 = (0.0, 0.0, 1.0)
    # (q, m, E, dt): one case per validation family; gathered E puts the bad
    # sample on the second particle so the first must not have been pushed.
    cases = (
        (1.0, 1.0, (0.0, 0.0, 0.0), NaN),            # dt not finite
        (1.0, 1.0, (NaN, 0.0, 0.0), 0.1),            # field sample not finite
        (NaN, 1.0, (0.0, 0.0, 0.0), 0.1),            # charge not finite
        (1.0, 0.0, (0.0, 0.0, 0.0), 0.1),            # mass not positive
        (1.0, NaN, (0.0, 0.0, 0.0), 0.1),            # mass not finite
    )
    for (q, m, E, dt) in cases, gathered in (false, true)
        ps = ParticleSet{1,Float64}(2; q, m)
        ps.x[1] .= 0.0
        ps.v[1] .= 1.0
        before = (copy(ps.x[1]), map(copy, ps.v))
        if gathered
            Eg = map(e -> [0.0, e], E)
            Bg = map(b -> [b, b], B0)
            @test_throws ArgumentError push_gathered!(ps, Eg, Bg, dt)
        else
            @test_throws ArgumentError push_uniform!(ps, E, B0, dt)
        end
        @test (ps.x[1], ps.v) == before
    end
    # push_uniform! validates B in a separate call from E
    ps = ParticleSet{1,Float64}(2)
    ps.x[1] .= 0.0
    ps.v[1] .= 1.0
    before = (copy(ps.x[1]), map(copy, ps.v))
    @test_throws ArgumentError push_uniform!(ps, (0.0, 0.0, 0.0), (0.0, Inf, 1.0), 0.1)
    @test (ps.x[1], ps.v) == before
end

@testset "LOAD-001 Maxwellian moments" begin
    N = 200_000
    u0 = (0.3, -0.2, 0.1)
    vth = (1.0, 1.5, 0.7)
    ps = ParticleSet{1,Float64}(N)
    load_maxwellian!(ps, MersenneTwister(20240625), u0, vth)
    z = 6.0                                         # 6σ CI → effectively never flaky
    for c = 1:3
        @test abs(mean(ps.v[c]) - u0[c]) < z * vth[c] / sqrt(N)
        @test abs(var(ps.v[c]) - vth[c]^2) < z * vth[c]^2 * sqrt(2 / N)
    end
end

@testset "LOAD-002 quiet start" begin
    N = 4096
    ps = ParticleSet{1,Float64}(N)
    load_lattice_1d!(ps, 0.0, 1.0)
    load_quiet_velocities!(ps, MersenneTwister(7), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    @test all(abs(sum(ps.v[c])) < 1e-10 for c = 1:3)   # exact thermal-momentum cancellation
    # low-k density noise: ρ̂(k₁) for the lattice is ~0; random load ~ √N
    ρ_quiet = abs(sum(p -> cis(-2π * ps.x[1][p]), 1:N))
    psr = ParticleSet{1,Float64}(N)
    load_uniform!(psr, MersenneTwister(99), (0.0,), (1.0,))
    ρ_rand = abs(sum(p -> cis(-2π * psr.x[1][p]), 1:N))
    @test ρ_quiet < ρ_rand / 50
    @test ρ_quiet < 1e-8
    # Regression: adjacent ± pairing must cancel low-k current Ĵ(k_m) = Σ v·e^{-ikx}.
    # A random load gives ~√N·vth ≈ 64; the old i ↔ i+N/2 pairing gave ~√(2N)·vth ≈ 90
    # at odd m. Bound verified ≥5× above the measured max (0.58 over 400 seeds).
    for c = 1:3, m = 1:3
        @test abs(sum(p -> ps.v[c][p] * cis(-2π * m * ps.x[1][p]), 1:N)) < 0.05 * sqrt(N)
    end
    # odd N: the last unpaired particle gets u0, so Σv = N·u0 to roundoff
    u0 = (0.3, -0.2, 0.1)
    pso = ParticleSet{1,Float64}(129)
    load_lattice_1d!(pso, 0.0, 1.0)
    load_quiet_velocities!(pso, MersenneTwister(5), u0, (1.0, 1.0, 1.0))
    @test all(abs(sum(pso.v[c]) - 129 * u0[c]) < 1e-12 for c = 1:3)
end

@testset "particle loaders reject invalid inputs" begin
    rng = MersenneTwister(11)
    ps = ParticleSet{1,Float64}(2)
    @test_throws ArgumentError load_lattice!(ps, (0.0,), (1.0,), (0,))
    ps2 = ParticleSet{2,Float64}(6)
    ps2.x[1] .= 42.0
    ps2.x[2] .= 43.0
    @test_throws ArgumentError load_lattice!(ps2, (0.0, 0.0), (1.0, 1.0), (-2, -3))
    @test all(==(42.0), ps2.x[1]) && all(==(43.0), ps2.x[2])
    g = FourierGrid((4,), (4.0,))
    @test_throws ArgumentError set_density_weight!(ps, NaN, g)
    @test_throws ArgumentError set_density_weight!(ps, -1.0, g)
    @test_throws ArgumentError load_maxwellian!(ps, rng, (NaN, 0.0, 0.0), (1.0, 1.0, 1.0))
    @test_throws ArgumentError load_maxwellian!(ps, rng, (0.0, 0.0, 0.0), (-1.0, 1.0, 1.0))
    @test_throws ArgumentError load_quiet_velocities!(ps, rng, (0.0, 0.0, 0.0), (Inf, 1.0, 1.0))
end

@testset "particle boundaries" begin
    # periodic wrap into [0,1)
    ps = ParticleSet{1,Float64}(4)
    ps.x[1] .= [-0.3, 1.2, 0.5, 2.7]
    apply_periodic!(ps, (0.0,), (1.0,))
    @test all(0 .<= ps.x[1] .< 1)
    @test ps.x[1] ≈ [0.7, 0.2, 0.5, 0.7]
    @test nparticles(ps) == 4

    # reflecting wall flips normal velocity
    ps = ParticleSet{1,Float64}(2)
    ps.x[1] .= [1.2, -0.3]
    ps.v[1] .= [1.0, -1.0]
    apply_reflecting!(ps, (0.0,), (1.0,))
    @test ps.x[1] ≈ [0.8, 0.3]
    @test ps.v[1] ≈ [-1.0, 1.0]
    @test nparticles(ps) == 2

    # Regression: x == hi mapped to 2h−h == h, outside the half-open box [lo,hi).
    ps = ParticleSet{1,Float64}(1)
    ps.x[1][1] = 10.0
    ps.v[1][1] = 1.0
    apply_reflecting!(ps, (0.0,), (10.0,))
    @test ps.x[1][1] < 10.0
    @test ps.v[1][1] == -1.0

    # absorbing removes only out-of-box particles
    ps = ParticleSet{1,Float64}(4)
    ps.x[1] .= [0.5, -0.1, 1.3, 0.9]
    ps.id .= UInt64[10, 11, 12, 13]
    @test apply_absorbing!(ps, (0.0,), (1.0,)) == 2
    @test nparticles(ps) == 2
    @test ps.x[1] ≈ [0.5, 0.9]
    @test ps.id == UInt64[10, 13]
end

@testset "particle boundaries reject non-finite positions before mutation" begin
    # (absorbing is covered in test_boundary_edges.jl)
    for apply! in (apply_periodic!, apply_reflecting!)
        ps = ParticleSet{1,Float64}(2)
        ps.x[1] .= [1.2, Inf]
        ps.v[1] .= [1.0, -1.0]
        @test_throws ArgumentError apply!(ps, (0.0,), (1.0,))
        @test ps.x[1][1] == 1.2 && isinf(ps.x[1][2])
        @test ps.v[1] == [1.0, -1.0]
    end
end
