# Energy fluxes, front shape and crossings of the shock models.
using HybridPlasmaPIC, Test, Main.TestSupport

const Q = Rational{BigInt}

# Call `f` while the first value of `a` is missing.
function without_first(f, a)
    value, a[1] = a[1], NaN
    try
        return f()
    finally
        a[1] = value
    end
end

# Set the fields (Ey, Bz, pe, n, ux, uy) of one node.
function set_node!(sh, node, values)
    for (a, value) in zip((sh.Ey, sh.Bz, sh.pe, sh.n, sh.ux, sh.uy), values)
        a[node] = value
    end
end

# The three fluxes and their sum in exact arithmetic, each rounded once.
function exact_flux(sh, node, kinetic = nothing)
    Ey, Bz, pe, n, ux, uy = map(a -> Q(a[node]), (sh.Ey, sh.Bz, sh.pe, sh.n, sh.ux, sh.uy))
    γ = Q(sh.γe)
    # The resistive field is the one-sided slope of Bz times the resistivity.
    slope = node == 1 ? Q(sh.Bz[2]) - Bz : Bz - Q(sh.Bz[node-1])
    Ey -= Q(sh.η) * slope / Q(sh.s.dx)
    kinetic = something(kinetic, n * (ux^2 + uy^2) * ux / 2)
    fluxes = (magnetic = Ey * Bz, kinetic, enthalpy = γ / (γ - 1) * pe * ux)
    return map(typeof(sh.γe), (; fluxes..., total = sum(fluxes)))
end

@testset "Every energy flux is rounded once in $T" for T in (Float32, Float64)
    big, small = sqrt(floatmax(T)), sqrt(floatmin(T))
    nodes = (
        (0.1, 1.3, 0.7, 1.9, -2.3, 0.4),
        # Products beyond the range cancel or belong to a finite sum.
        (big, 1 / big, 4small, big, -small, small),
        # The magnetic flux cancels the other two up to the last digits.
        (4, 1, 1, 1, -1, nextfloat(zero(T))),
    )
    for wall in nodes, inflow in nodes
        # Only the two boundary nodes count.
        sh = PerpShock(4, T(3); γe = 1.4)
        fill!(sh.n, NaN)
        set_node!(sh, 1, wall)
        set_node!(sh, 4, inflow)
        flux = boundary_energy_flux(sh)
        @test isequal(map(first, flux), exact_flux(sh, 4))
        @test isequal(map(last, flux), exact_flux(sh, 1))
    end
end

@testset "The ions carry their full kinetic energy through a boundary" begin
    sh = PerpShock(4, 3.0)
    foreach(node -> set_node!(sh, node, (0.1, 1.3, 0.7, 1.9, -2.3, 0.4)), (1, 4))
    ps = ParticleSet{1,Float64}(4)
    ps.x[1] .= (0, 0.25, 1.5, 2.5)
    foreach((a, v) -> a .= v, ps.v, ((1, -2, 5, 3), (0.5, 0.25, 5, -1), (0, 1, 5, 0.1)))
    ps.weight .= (0.3, 0.7, 9, 1.1)
    # Energy flux of one ion with its share of a cloud. The factor 1/2 of the energy cancels
    # the one of the volume of a boundary node.
    flux(p, share) = share * Q(ps.weight[p]) * sum(v -> Q(v[p])^2, ps.v) * Q(ps.v[1][p])
    result = boundary_energy_flux(sh; ps)
    @test map(last, result) == exact_flux(sh, 1, flux(1, 1) + flux(2, 3 // 4))
    @test map(first, result) == exact_flux(sh, 4, flux(4, 1 // 2))
    damaged(a) = () -> without_first(() -> boundary_energy_flux(sh; ps), a)
    check_inputs(
        "particle positions must" => damaged(ps.x[1]),
        "particle velocities vx must" => damaged(ps.v[1]),
        "particle velocities vy must" => damaged(ps.v[2]),
        "particle velocities vz must" => damaged(ps.v[3]),
        "particle weights must" => damaged(ps.weight),
        "shock fields must be finite at both boundaries" => damaged(sh.pe),
        "shock fields must be finite at both boundaries" => damaged(view(sh.Bz, 2:2)),
    )
end

# A shock whose front in column j is at x = positions[j]. The cells have a width of 0.5.
function rippled(positions)
    sh = PerpShock2D(12, length(positions), 5.5, 4.0)
    for j in axes(sh.Bz, 2), i in axes(sh.Bz, 1)
        # The field at the wall is lower than behind the front.
        sh.Bz[i, j] = sh.x[i] < positions[j] ? (i == 1 ? 2.5 : 3) : 1
    end
    return sh
end

@testset "A ripple gives its wave number and its period" begin
    # x = 3 + cos(pi*j/2) has two waves over the length 4.
    positions = [4, 3, 2, 3, 4, 3, 2, 3]
    sh = rippled(positions)
    @test shock_surface(sh) == (positions, 3.0, sqrt(0.5))
    spectrum = shock_surface_spectrum(sh)
    @test spectrum.ky ≈ 2pi .* (0:4) ./ 4
    @test spectrum.Ps ≈ [0, 0, 32, 0, 0] atol = 1e-12
    @test (spectrum.xs, spectrum.mean_xs) == (positions, 3)
    coherence = transverse_coherence(sh)
    @test coherence.dy == 0:0.5:3.5
    @test coherence.C ≈ [1, 0, -1, 0, 1, 0, -1, 0] atol = 1e-14
    # The spectrum of an odd number of columns holds the whole variance too.
    odd = shock_surface_spectrum(rippled([4, 3, 2, 3.5, 1]))
    @test length(odd.ky) == 3
    @test sum(odd.Ps) ≈ 5 * sum(abs2, [4, 3, 2, 3.5, 1] .- 2.7)
    # A flat front has no correlation, and without a drop it is at the inflow.
    flat = rippled(fill(9, 4))
    @test shock_surface(flat) == (fill(5.5, 4), 5.5, 0)
    @test all(isnan, transverse_coherence(flat).C)
end

@testset "Crossings of a moving surface and their energy" begin
    ps = ParticleSet{1,Float64}(3; m = 2.0)
    logger = CrossingLogger()
    at(x, v) = (ps.x[1] .= x; ps.v[2] .= v)
    at((1, 2, 3), (1, 1, 1))
    @test log_crossings!(logger, ps, 2) == 0
    # The first ion goes up and the third one down. The second one starts on the surface.
    at((4, 5, 1), (3, 9, 2))
    @test log_crossings!(logger, ps, 2.5) == 2
    @test energy_gain(logger) == (9 - 1) + (4 - 1)
    # Touching the surface is no crossing. The old position then counts no more.
    at((3, 5, 1), (0, 0, 0))
    @test log_crossings!(logger, ps, [3.0, 4.0, 2.0]) == 0
    # The ions keep their identity when they change places in memory.
    reverse!(ps.id)
    at((1, 5, 4), (1, 0, 3))
    @test log_crossings!(logger, ps, [3.0, 4.0, 3.0]) == 0
    at((5, 5, 1), (2, 0, 3))
    @test log_crossings!(logger, ps, 3.0) == 2
    @test crossing_count(logger) == 4
    @test energy_gain(logger) == 11 + (4 - 1) + (9 - 9)
    @test CrossingLogger{Float32}().gain === CrossingLogger(Float32).gain === 0.0f0
    old = contents(logger)
    check(x) = () -> log_crossings!(logger, ps, x)
    damaged(a) = () -> without_first(check(1), a)
    check_inputs(
        "x_surface length must match the particle count" => check([1.0]),
        "x_surface must" => check([1.0, NaN, 1.0]),
        "x_surface must be finite" => check(NaN),
        "particle positions must" => damaged(ps.x[1]),
        "particle velocities vx must" => damaged(ps.v[1]),
        "particle velocities vy must" => damaged(ps.v[2]),
        "particle velocities vz must" => damaged(ps.v[3]),
    )
    @test isempty(differences(contents(logger), old))
end

@testset "Ions that move back at the inflow" begin
    # The band of three cells of the width 0.5 starts at x = 4.
    x, vx = [3.9, 4, 4.5, 5.5, 5.6, 5], [1, 1, -1, 0, 1, 2]
    for (D, sh) in ((1, PerpShock(12, 5.5)), (2, PerpShock2D(12, 2, 5.5, 1.0)))
        ps = ParticleSet{D,Float64}(6)
        foreach(a -> a .= x, ps.x)
        ps.v[1] .= vx
        @test boundary_reflection_fraction(sh, ps) == 2 / 4
        @test boundary_reflection_fraction(sh, ps; ncells = 1) == 1 / 2
        ps.x[1] .= 1
        @test boundary_reflection_fraction(sh, ps) == 0
        ps.v[1][1] = NaN
        check_inputs(
            "ncells must be positive" => () -> boundary_reflection_fraction(sh, ps; ncells = 0),
            "particle velocities must" => () -> boundary_reflection_fraction(sh, ps),
        )
        ps.x[1][1] = NaN
        @test_throws "particle positions must" boundary_reflection_fraction(sh, ps)
    end
end

@testset "The frame of normal incidence removes the flow along the shock" begin
    u, B = (3.0, 4.0, 5.0), (0.0, 0.0, 1.0)
    @test normal_incidence_frame(u, B, (2, 0, 0)) == (0, 4, 5)
    # Along (1, 2, 2)/3 the flow has the part 7*(1, 2, 2)/3.
    @test collect(normal_incidence_frame(u, B, (1, 2, 2))) ≈ [2 / 3, -2 / 3, 1 / 3]
    @test normal_incidence_frame(u, B, (0, 0, 0)) == (0, 0, 0)
    check_inputs(
        "u[1] must be finite" => () -> normal_incidence_frame((NaN, 0.0, 0.0), B, B),
        "B[1] must be finite" => () -> normal_incidence_frame(u, (Inf, 0.0, 0.0), B),
        "n_hat[1] must be finite" => () -> normal_incidence_frame(u, B, (NaN, 0.0, 0.0)),
    )
end

@testset "The front is the steepest place of the smoothed field" begin
    x = collect(0:0.5:5.0)
    step(high, low) = [xi < 2.75 ? high : low for xi in x]
    # Two passes of the filter (1, 2, 1)/4 spread a jump of 2 to slopes of 2*6/16 per cell.
    @test shock_front(step(3.0, 1.0), x) == (3.0, 2 / (0.75 / 0.5))
    @test shock_front(step(3.0, 1.0), x; smooth = 0) == (3.0, 0.5)
    @test shock_front(step(1.0f0, 3.0f0), Float32.(x); smooth = 1) == (3.0f0, 1.0f0)
    # Jumps next to the boundaries do not count.
    spikes = step(3.0, 1.0)
    spikes[1], spikes[end] = 13, 20
    @test first(shock_front(spikes, x; smooth = 0)) == 3
    # The field of the smallest grids has no interior.
    @test shock_front([3.0, 1.0], [0.0, 2.0]) == (2.0, 2.0)
    @test isnan(last(shock_front(fill(1.0, 6), collect(1.0:6))))
    front(Bz, x; options...) = () -> shock_front(Bz, x; options...)
    check_inputs(
        "Bz and x must be nonempty" => front(Float64[], Float64[]),
        "Bz and x must have the same length" => front([1.0, 2.0], [1.0]),
        "at least two samples" => front([1.0], [1.0]),
        "smooth must be ≥ 0" => front([1.0, 2.0], [1.0, 2.0]; smooth = -1),
        "Bz must" => front([1.0, NaN], [1.0, 2.0]),
        "x must" => front([1.0, 2.0], [1.0, NaN]),
        "x must be strictly increasing" => front([1.0, 2.0], [1.0, 1.0]),
    )
end
