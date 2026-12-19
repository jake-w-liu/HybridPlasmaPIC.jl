module TestEvolvingGyrotropic
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# Structural equality, since `isequal` compares receipt structs by identity.
function same(a, b)
    typeof(a) === typeof(b) || return false
    a isa Union{Number,Symbol,AbstractString,Nothing,Type} && return isequal(a, b)
    a isa AbstractArray && return axes(a) == axes(b) && all(splat(same), zip(a, b))
    return all(i -> same(getfield(a, i), getfield(b, i)), 1:fieldcount(typeof(a)))
end
packet(st, species) = deepcopy(H._checkpoint_state(st, species))

function rejects(st, species, dt, message)
    before = packet(st, species)
    @test_throws message step!(st, species, dt)
    @test same(packet(st, species), before)
end

# A fresh owner loaded from either format must continue bit for bit.
function continues((r, rs), (a, as), st, species, dt)
    mktempdir() do dir
        save_checkpoint(joinpath(dir, "raw"), st, species)
        archive_run(joinpath(dir, "archive"), st, species; rng_seed = 5)
        load_checkpoint!(r, rs, joinpath(dir, "raw"))
        load_archive!(a, as, joinpath(dir, "archive"))
    end
    @test same(packet(a, as), packet(st, species))
    step!(st, species, dt)
    step!(r, rs, dt)
    @test same(packet(r, rs), packet(st, species))
end

spread(a) = (maximum(a) - minimum(a)) / minimum(a)

# Uniform plasma with a sinusoidal compression along x, B along one axis.
function compression(axis; minimum_B = 1e-6)
    ps = ParticleSet{1,Float64}(64)
    ps.x[1] .= ((1:64) .- 1 / 2) ./ 4
    ps.weight .= 1 / 4
    @. ps.v[1] = sinpi(ps.x[1] / 8) / 4
    model = HybridModel(EvolvingCGLElectrons(minimum_B))
    st = HybridStepper(FourierGrid((16,), (16.0,)), model, CIC(), 64)
    return seed!(st, axis), ps
end
function seed!(st, axis)
    pressure = gyrotropic_electron_pressures(st)
    fill!(pressure.perpendicular, 0.1)
    fill!(pressure.parallel, 0.15)
    st.fields.B[axis] .= 1
    return st
end

@testset "Compression keeps the double adiabatic invariants" begin
    # p_perp/(nB) and p_par*B^2/n^3 are constant. Across B, flux freezing gives
    # n ~ B, so p_perp ~ B^2 and p_par ~ B. Along B the field is constant, so
    # p_perp ~ n and p_par ~ n^3. A NumPy port of this case gives spreads of 3e-11
    # and 2e-10 from products on the grid for compressions of 0.1. Allow 1e-9.
    # p_par and B share the same linear rows, which leaves only rounding there.
    across, ps = compression(3)
    init!(across, ps)
    foreach(_ -> step!(across, ps, 1 / 16; NB = 2), 1:8)
    p, B = gyrotropic_electron_pressures(across), across.fields.B[3]
    @test spread(B) > 0.05
    @test spread(p.parallel ./ B) <= 256eps()
    @test spread(p.perpendicular ./ B .^ 2) <= 1e-9

    along, ions = compression(1)
    init!(along, ions)
    foreach(_ -> step!(along, ions, 1 / 16; NB = 2), 1:8)
    p = gyrotropic_electron_pressures(along)
    @test all(==(1), along.fields.B[1]) && spread(p.perpendicular) > 0.05
    @test spread(p.parallel ./ p.perpendicular .^ 3) <= 1e-9

    d = gyrotropic_electron_diagnostics(along)
    stored = sum(Q, p.perpendicular) + sum(Q, p.parallel) / 2
    @test stored == d.history.initial_energy + d.history.cumulative.pressure_energy_change
    continues(compression(3), compression(3), across, ps, 1 / 32)

    # One step lowers B to about 1 - (pi/32)/4, below the admitted minimum.
    st, population = compression(3; minimum_B = 0.99)
    init!(st, population)
    rejects(st, population, 1 / 4, "below minimum_B")
end

function implicit_compression()
    g = FourierGrid((4,), (4.0,))
    species = [ParticleSet{1,Float64}(4)]
    species[1].x[1] .= 0:3
    species[1].v[1] .= [0, 1 / 4, 0, -1 / 4]
    st = ImplicitHybridStepper(g, HybridModel(EvolvingCGLElectrons(1e-6)), CIC(), species)
    return seed!(st, 3), species
end

@testset "The implicit step keeps the same invariants" begin
    st, species = implicit_compression()
    init!(st, species)
    p, B = gyrotropic_electron_pressures(st), st.fields.B[3]
    energy() = sum(Q, p.perpendicular) + sum(Q, p.parallel) / 2
    opening = energy()
    step!(st, species, 1 / 16)
    solver, report = st.last_report.solver, st.last_report.gyrotropic_pressure
    @test spread(B) > 0.02
    # Proportional midpoint rows differ only by their two solver residuals and rounding.
    @test maximum(abs, p.parallel .- 0.15 .* B) <= 4 * solver.tolerance + 64eps()
    # The midpoint truncation is 1.5e-5 in a port of these rows.
    @test spread(p.perpendicular ./ B .^ 2) <= 3e-5
    @test report.delta_electron == energy() - opening
    @test report.energy_change == sum(report.defects)
    continues(implicit_compression(), implicit_compression(), st, species, 1 / 32)
end

# Ions between the nodes, with a sinusoidal flow along x.
function implicit_flow(axis; cells = 4, per_cell = 1, speed = 1 / 4, minimum_B = 1e-6)
    count = cells * per_cell
    species = [ParticleSet{1,Float64}(count)]
    species[1].x[1] .= ((1:count) .- 1 / 2) ./ per_cell
    species[1].weight .= 1 / per_cell
    @. species[1].v[1] = speed * sinpi(2 * species[1].x[1] / cells)
    g, model = FourierGrid((cells,), (1.0 * cells,)), HybridModel(EvolvingCGLElectrons(minimum_B))
    return seed!(ImplicitHybridStepper(g, model, CIC(), species), axis), species
end

@testset "Implicit compression along the field" begin
    st, species = implicit_flow(1; cells = 8, per_cell = 2)
    init!(st, species)
    step!(st, species, 1 / 4)
    p = gyrotropic_electron_pressures(st)
    @test all(==(1), st.fields.B[1]) && spread(p.perpendicular) > 0.05
    # p_par / p_perp^3 stays uniform up to the midpoint truncation, 3.9e-4 in a port.
    @test spread(p.parallel ./ p.perpendicular .^ 3) <= 8e-4
end

@testset "Implicit steps refuse inadmissible endpoints" begin
    inadmissible = H.ImplicitHybridConvergenceError
    # The expanding plasma lowers B by 7%.
    st, species = implicit_flow(3; minimum_B = 0.99)
    init!(st, species)
    rejects(st, species, 1 / 4, inadmissible)
    # The midpoint pressures of this long step are positive, but a port finds
    # p_par = -0.045 at its end.
    st, species = implicit_flow(1; speed = 1.0)
    init!(st, species)
    rejects(st, species, 1, inadmissible)
end

# Five cells have no Nyquist mode. One ion rests on each node.
function oblique(flow, mass; By = zeros(5), Bz = fill(0.8, 5))
    species = [ParticleSet{1,Float64}(5; m = mass)]
    species[1].x[1] .= 0:4
    foreach(fill!, species[1].v, flow)
    st = ImplicitHybridStepper(
        FourierGrid((5,), (5.0,)),
        HybridModel(EvolvingCGLElectrons(1e-6)),
        CIC(),
        species;
        nonlinear_atol = 1e-12,
        nonlinear_rtol = 0.0,
    )
    foreach(copyto!, st.fields.B, (fill(0.6, 5), By, Bz))
    pressure = gyrotropic_electron_pressures(st)
    fill!(pressure.perpendicular, 0.1)
    fill!(pressure.parallel, 0.3)
    return init!(st, species), species
end
transverse(st) = [st.fields.B[2], st.fields.B[3], values(gyrotropic_electron_pressures(st))...]

@testset "A uniform oblique plasma stays unchanged" begin
    st, species = oblique((1 / 4, 1 / 8, 0), 1.0)
    before, velocities = deepcopy(transverse(st)), deepcopy(species[1].v)
    step!(st, species, 1 / 2)
    @test all(map((a, b) -> maximum(abs, a .- b) <= 8eps(), transverse(st), before))
    @test all(map((a, b) -> maximum(abs, a .- b) <= 8eps(), species[1].v, velocities))
end

# Fixed-point solution of the midpoint rule for unit density and ions at rest. The
# electrons carry u = -curl(B), and A = bb:grad(u) exchanges the two pressures.
function oblique_step(start, dt)
    weight(i) = iszero(i) ? 0.0 : (iseven(i) ? 1 : -1) * pi / 5 / sinpi(i / 5)
    slope(a) = [sum(k -> weight(j - k) * a[k], 1:5) for j = 1:5]
    function rates(By, Bz, perp, parallel)
        uy, uz = slope(Bz), -slope(By)
        B2 = @. 0.6^2 + By^2 + Bz^2
        stress = @. 0.6 * (parallel - perp) / B2
        Ey = -0.6 .* uz .- slope(stress .* By)
        Ez = 0.6 .* uy .- slope(stress .* Bz)
        A = 0.6 .* (By .* slope(uy) .+ Bz .* slope(uz)) ./ B2
        return [slope(Ez), -slope(Ey), perp .* A, -2 .* parallel .* A]
    end
    state = start
    for _ = 1:100
        state = start .+ dt .* rates(((start .+ state) ./ 2)...)
    end
    return state
end

@testset "Oblique stress work matches an independent coupled step" begin
    By = [sinpi(2i / 5) / 4 for i = 0:4]
    Bz = [0.8 + cospi(2i / 5) / 8 for i = 0:4]
    # Ions of mass 2^60 stay at rest.
    st, species = oblique((0, 0, 0), 2.0^60; By, Bz)
    expected = oblique_step(deepcopy(transverse(st)), 1 / 8)
    step!(st, species, 1 / 8)
    @test all(map((a, b) -> maximum(abs, a .- b) <= 1e-10, transverse(st), expected))
    # The field gives up the energy that the electrons gain.
    report = st.last_report.gyrotropic_pressure
    @test report.delta_electron > 5e-4
    @test abs(report.energy_change) <= 1e-10
end

# With ions at rest, a circular wave keeps |B| and both pressures uniform at any
# amplitude. Its frequency is k^2 (Bx - (p_par - p_perp) Bx / B^2). The midpoint field is
# shorter by cos(angle / 2), where angle is the phase of one step.
function circular_wave_angle(k, amplitude, dt)
    angle = 0.0
    for _ = 1:200
        B2 = 0.6^2 + (amplitude * cos(angle / 2))^2
        angle = 2 * atan(dt * k^2 * (0.6 - 0.2 * 0.6 / B2) / 2)
    end
    return angle
end

@testset "Pressure anisotropy slows a finite whistler, mode $mode" for mode in (1, -1, 2)
    amplitude, steps, dt = 1 / 4, 4, 1 / 2
    phase(angle) = [2 * pi * mode * i / 5 + angle for i = 0:4]
    By, Bz = amplitude .* cos.(phase(0)), amplitude .* sin.(phase(0))
    st, species = oblique((0, 0, 0), 2.0^60; By, Bz)
    foreach(_ -> step!(st, species, dt), 1:steps)
    k = 2 * pi * mode / 5
    angle = steps * circular_wave_angle(k, amplitude, dt)
    turned = phase(angle)
    expected = [amplitude .* cos.(turned), amplitude .* sin.(turned), fill(0.1, 5), fill(0.3, 5)]
    @test all(map((a, b) -> maximum(abs, a .- b) <= 1e-10, transverse(st), expected))
    # An isotropic pressure would turn the wave much further.
    @test steps * 2 * atan(dt * k^2 * 0.6 / 2) - angle > 0.8
end

function conducting(closure; pe, B = (0, 0, 1), mass = 1)
    g = FourierGrid((4,), (4.0,))
    ps = ParticleSet{1,Float64}(4; m = mass)
    ps.x[1] .= 0:3
    st = HybridStepper(g, HybridModel(closure; nfloor = 1 / 2), NGP(), 4)
    st.fields.pe .= pe
    foreach(fill!, st.fields.B, B)
    return st, ps
end

# Four-node Fourier rows for unit density and a uniform field with x direction
# cosine b. The cap uses the full flux along B, including its part outside x.
function spitzer_entropy_rate(p, b, c)
    k = BigFloat(pi) / 2
    odd(a) = [k * (a[mod1(i + 1, 4)] - a[mod1(i - 1, 4)]) / 2 for i = 1:4]
    nyquist(a) = [k * (a[1] - a[2] + a[3] - a[4]) / 2 * (isodd(i) ? 1 : -1) for i = 1:4]
    θ = BigFloat.(p)
    κ = c.κ_parallel .* (θ ./ c.reference_temperature) .^ (BigFloat(5) / 2)
    cap = c.α .* θ .* sqrt.(θ ./ c.electron_mass)
    g, gn = odd(θ), nyquist(θ)
    limiter = @. κ * b^2 / (1 + κ * sqrt((b * g)^2 + (b^2 * gn)^2) / cap)
    heat = odd(limiter .* g) .- nyquist(limiter .* gn)
    return sum(heat ./ θ)
end

@testset "Spitzer conduction follows the field and produces entropy" begin
    options = (κ_parallel = 1 / 32, electron_mass = 1 / 2, reference_temperature = 3 / 2)
    closure, pe = FieldAlignedSpitzerConductingElectrons(2; options...), [17, 15.5, 17, 14.5] / 16
    for (B, b) in (((0, 0, 1), 0), ((1, 0, 0), 1), ((3, 4, 0), big(3) / 5))
        build() = conducting(closure; pe, B)
        st, ps = build()
        init!(st, ps)
        d = electron_conduction_diagnostics(st, ps)
        # The represented four-node rows keep 1024 eps per cell, as in the
        # isotropic law. Four cells divided by temperatures above 0.9 give 8192 eps.
        @test abs(d.entropy_rate - spitzer_entropy_rate(pe, b, closure)) <= 8192eps()
        @test iszero(d.internal_energy_rate)
        @test iszero(b) ? iszero(d.entropy_rate) : d.entropy_rate > 5e-4
        step!(st, ps, 1 / 512)
        @test iszero(b) || st.fields.pe != pe
        continues(build(), build(), st, ps, 1 / 1024)
    end
end

# Saturated face law for unit density and spacing, one SSPRK2 map over h/2.
function face_map(p, h, c)
    function face_flux(a, b)
        hot, classical = max(a, b), c.κ * (a - b)
        cap = c.α * hot * sqrt(hot / c.electron_mass)
        return classical * cap / (cap + abs(classical))
    end
    function euler(a)
        right = face_flux.(a, circshift(a, -1))
        return a .- h / 2 * (c.γ - 1) .* (right .- circshift(right, 1))
    end
    return (p .+ euler(euler(p))) ./ 2
end

@testset "Face conduction follows the capped law and conserves energy" begin
    options = (kappa = 1 / 4, electron_mass = 1 / 2, alpha = 1 / 2)
    closure = FaceFluxLimitedConductingElectrons(2; options...)
    for pe in ([1.0, 0.25, 0.5, 2.0], [0.0, 1.0, 1.0, 1.0])
        # Ions of mass 2^60 stay at rest, so only the two half maps act.
        build() = conducting(closure; pe, mass = 2.0^60)
        st, ps = build()
        init!(st, ps)
        step!(st, ps, 1 / 2)
        expected = face_map(face_map(BigFloat.(pe), 1 / 2, closure), 1 / 2, closure)
        # Each map stores four rounded pressures from eight rounded cap roots.
        @test maximum(abs, st.fields.pe .- expected) <= 64eps()
        d = face_flux_conduction_diagnostics(st).last
        @test abs(sum(Q, st.fields.pe) - sum(Q, pe)) <= 64eps()
        @test d.maps == 2 && 0.03 < d.max_cap_fraction_squared < 1
        @test d.negative_entropy_maps == 0
        @test iszero(pe[1]) ? d.warmed_cells == 1 : d.finite_entropy_bounds[1] > 0
        # Positivity needs h * kappa * (gamma - 1) / (n * dx^2) < 1.
        rejects(st, ps, 4, "strict positive transport bound")
        continues(build(), build(), st, ps, 1 / 4)
    end
end

# Each cell of a 2x2 checkerboard has two faces per axis to the other temperature.
# With B along x, K = diag(1, 3/4), so the outgoing flux is (4, 3) times a scalar.
function joint_half_map(pair, spitzer, dt)
    coefficient(t) = spitzer ? (t / 4)^2.5 : 1.0
    function euler((hot, cold))
        mobility = if iszero(cold)
            coefficient(hot)
        else
            2 * hot * cold * (coefficient(hot) + coefficient(cold)) / (hot + cold)^2
        end
        flux, cap = mobility * (hot - cold), (spitzer ? 1 / 32 : 1.0) * hot^1.5
        amount = dt / 2 * 14flux * cap / (cap + 5flux)
        return hot - amount, cold + amount
    end
    return map((a, b) -> (a + b) / 2, pair, euler(euler(pair)))
end

@testset "Joint face conduction caps the flux vector of each donor cell" begin
    dt = 1 / 256
    options = (kappa_parallel = 1.0, kappa_perpendicular = 0.5, electron_mass = 1.0)
    for spitzer in (false, true), cold in (0.0, 0.5)
        limits = (alpha = spitzer ? 1 / 32 : 1.0, reference_temperature = spitzer ? 4.0 : nothing)
        closure = JointFaceFluxLimitedConductingElectrons(2.0; options..., limits...)
        function build()
            local st, ps
            ps = ParticleSet{2,Float64}(4)
            ps.x[1] .= (0.0, 0.5, 0.0, 0.5)
            ps.x[2] .= (0.0, 0.0, 0.5, 0.5)
            fill!(ps.weight, 1 / 4)
            grid = FourierGrid((2, 2), (1.0, 1.0))
            st = HybridStepper(grid, HybridModel(closure; nfloor = 0.5), NGP(), 4)
            fill!(st.fields.B[1], 1)
            st.fields.pe .= [1.0 cold; cold 1.0]
            return st, ps
        end
        st, ps = build()
        init!(st, ps)
        hot, warm = joint_half_map(joint_half_map((1.0, cold), spitzer, dt), spitzer, dt)
        step!(st, ps, dt)
        @test maximum(abs, st.fields.pe .- [hot warm; warm hot]) <= 16eps()
        d = face_flux_conduction_diagnostics(st).last
        @test d.maps == 2 && d.warmed_cells == (iszero(cold) ? 2 : 0)
        @test 0 < d.max_cap_fraction_squared < 1
        continues(build(), build(), st, ps, dt)
    end
end
end # module
