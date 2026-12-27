# One step of the shock models in one to three dimensions against dense matrices.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

include("support/shocks.jl")
const H = HybridPlasmaPIC

const SIZES, LENGTHS = (5, 4, 3), (2.0, 3.0, 1.7)
# The large floor of the density also acts on some of the nodes.
const PARAMETERS = (Te = 0.3, γe = 1.5, η = 0.1, τ = 0.7, B0 = 1.2, nfloor = 0.9)

function ready(T, D; count = 60, options...)
    sizes, lengths = SIZES[1:D], LENGTHS[1:D]
    sh = disturb!(shock(T, sizes, lengths; PARAMETERS..., options...); seed = 3)
    ps = ions(T, lengths, count; seed = D)
    start!(sh, ps)
    return grid(sizes, lengths), sh, ps
end

@testset "One step in $D dimensions in $T" for D = 1:3, T in (Float32, Float64)
    g, sh, ps = ready(T, D)
    before = state(g, sh)
    n, u = moments(g, ps, PARAMETERS)
    pe = 0.3 .* n .^ 1.5
    check_state(g, sh, (; n, u, before.B, pe, E = ohm(g, n, u, before.B, pe, PARAMETERS)))
    @test any(<(0.9), n) && any(>(0.9), n)
    rows = moved(g, ps, before, 0.25)
    # Some ions meet the wall and some leave through the inflow boundary.
    @test any(row -> row.x[1] < 0, rows)
    @test 0 < length(kept(g, rows)) < 60
    # Division by an unconverted BigInt would promote the field step to BigFloat.
    @test take_step!(sh, ps, 0.25; NB = big(3)) === sh
    check_particles(ps, kept(g, rows))
    check_state(g, sh, advanced(g, ps, before.B, pe, PARAMETERS, 0.25, 3))
    n = copy(sh.n)
    fill!(sh.n, 0)
    (deposit_moments!, deposit_moments2d!, deposit_moments3d!)[D](sh, ps)
    @test sh.n == n
end

@testset "Zero exterior resistive flux in $T" for T in (Float32, Float64)
    g, sh, ps = ready(T, 1)
    before = state(g, sh)
    opening = contents(before, ps)
    @test_throws ArgumentError step_shock!(sh, ps, 0.25; resistive_boundary = :unknown)
    @test isempty(differences(contents(state(g, sh), ps), opening))
    # Form the negative weighted adjoint of the edge gradient. This also
    # checks advection, SAT and the updated particle force at the endpoints.
    n, dx = g.n[1], g.h[1]
    G = diff(Matrix{Float64}(I, n, n); dims = 1) ./ dx
    g.second .= -dx .* (G' * G) ./ vec(g.volume)
    rows = kept(g, moved(g, ps, before, 0.25))
    @test step_shock!(sh, ps, 0.25; NB = 3, resistive_boundary = :zero_flux) === sh
    check_particles(ps, rows)
    check_state(g, sh, advanced(g, ps, before.B, before.pe, PARAMETERS, 0.25, 3))

    # With zero resistivity the choice has no physical effect.
    g, sh, ps = ready(T, 1; η = 0)
    other, control = deepcopy(sh), deepcopy(ps)
    step_shock!(sh, ps, 0.25)
    step_shock!(other, control, 0.25; resistive_boundary = :zero_flux)
    @test isempty(differences(contents(state(g, sh), ps), contents(state(g, other), control)))
end

@testset "Magnetic diffusion of a cosine with insulated ends" begin
    # No ion flux or inflow penalty. The exact rate on [0,1] is -ηπ² for
    # the first nonuniform cosine. Keep dt proportional to dx².
    errors = map((8, 16, 32)) do cells
        sh = PerpShock(cells + 1, 1.0; η = 0.5, τ = 0, Te = 0)
        ps = ParticleSet{1,Float64}(0)
        wave = cospi.(sh.x)
        sh.Bz .= 1 .+ wave
        init_shock!(sh, ps)
        steps = cells^2 ÷ 16
        for _ = 1:steps
            step_shock!(sh, ps, 1 / (32steps); NB = 1, resistive_boundary = :zero_flux)
        end
        @test dot(sh.s.H, sh.Bz) ≈ 1 atol = 64eps()
        maximum(abs, sh.Bz .- (1 .+ exp(-π^2 / 64) .* wave))
    end
    for i = 1:2
        @test log2(errors[i] / errors[i+1]) ≈ 2 atol = 0.05
    end
end

# Without `κe` the heat diffuses like the magnetic field.
@testset "The electron energy equation replaces the power law ($options)" for options in
                                                                              ((;), (; κe = 0.03))
    g, sh, ps = ready(Float64, 1; closure = :energy, options...)
    sh.pe[2:4] .= 0
    before = state(g, sh)
    take_step!(sh, ps, 0.25; NB = 1)
    parameters = (; PARAMETERS..., options...)
    expected = advanced(g, ps, before.B, before.pe, parameters, 0.25, 1; energy = true)
    check_state(g, sh, expected)
    @test any(==(0.9 * 0.3), sh.pe) # the floor
    @test !(sh.pe ≈ 0.3 .* sh.n .^ 1.5)
end

@testset "Pressure fluxes cancel before overflow ($T)" for T in (Float32, Float64)
    Te = floatmax(T)
    for κe in (0, 0.02), velocity in (0, 1)
        sh = PerpShock(9, T(8); Te, η = 0, τ = 0, B0 = 0, closure = :energy, κe)
        ps = ParticleSet{1,T}(8)
        ps.x[1] .= (1:8) .- 0.5
        fill!(ps.v[1], velocity)
        init_shock!(sh, ps)
        @test all(==(Te), sh.pe) && all(isone, sh.n)
        bath = (; V1 = 1, vthi = 0, V2 = 1, vth2 = 0, B_down = 0, p_up = 1, pe_down = Te)
        bc = LeroyBoundary(Xoshiro(2); bath...)
        step_leroy_shock!(sh, ps, 1 / 8; bc, fixed_states = :both)
        @test all(==(Te), sh.pe) && all(iszero, sh.Ex)
        @test all(==(velocity), sh.ux)
    end
    # Check the sign and size of a nonzero conductive rate as well.
    sh = PerpShock(5, T(4); Te, η = 0, closure = :energy, κe = 1 / 4)
    sh.pe .= (Te, Te, Te / 2, Te, Te)
    H._pe_energy_rhs!(sh.k1, sh.pe, sh, sh.γe)
    @test sh.k1 == [0, -Te / 8, Te / 4, -Te / 8, 0]
    # With pressure constant the rate is heating minus γ p div(u).
    fill!(sh.pe, Te)
    fill!(sh.ux, 1)
    fill!(sh.Fb, Te / 4)
    H._pe_energy_rhs!(sh.k1, sh.pe, sh, T(2))
    @test sh.k1 == [0, Te / 4, Te / 4, Te / 4, 0]
    sh.ux[3] += T(1 / 4)
    H._pe_energy_rhs!(sh.k1, sh.pe, sh, T(2))
    @test sh.k1 == [0, 0, Te / 4, Te / 2, 0]
    sh.ux[3] = 4
    @test_throws "nonfinite shock field" H._pe_energy_rhs!(sh.k1, sh.pe, sh, T(2))
end

@testset "A steep ramp of the electron pressure moves without oscillations" begin
    sh = PerpShock(41, 4.0; Te = 1, γe = 5 / 3, η = 0, closure = :energy)
    fill!(sh.n, 1) # This gives the pressure 1 at the inflow.
    fill!(sh.ux, -1)
    sh.pe .= ifelse.(1:41 .<= 25, 10, 1)
    before = sum(sh.pe)
    foreach(_ -> H._rk4_pe_energy!(sh, 0.02, 10.0), 1:50)
    @test all(p -> 1 - 1e-12 <= p <= 10 + 1e-12, sh.pe)
    # In the time 1 the ramp crosses ten cells.
    @test before - sum(sh.pe) ≈ 90 rtol = 1e-12
end

const CLOSURES = (:polytropic, :energy)

@testset "Lost ions return from one of two baths ($closure, $pressure)" for closure in CLOSURES,
    pressure in ((;), (; pe_down = 2.5))

    g, sh, ps = ready(Float64, 1; closure)
    before = state(g, sh)
    rows = moved(g, ps, before, 0.25)
    bath = (; V1 = 2.0, vthi = 0.3, V2 = 0.5, vth2 = 0.4, B_down = 3.0, p_up = 0.5, pressure...)
    # The same random numbers give the bath and the velocity of every returned ion.
    rng, sides = Xoshiro(5), Bool[]
    rows = map(rows) do row
        0 <= row.x[1] <= 2 && return row
        upstream = rand(rng) < 0.5
        push!(sides, upstream)
        x = upstream ? 2 - 2e-6 : 2e-6
        normal = upstream ? -flux_speed(rng, 2.0, 0.3) : flux_speed(rng, -0.5, 0.4)
        width = upstream ? 0.3 : 0.4
        (; x = (x, 0.0, 0.0), v = (normal, width * randn(rng), width * randn(rng)), row.id)
    end
    @test any(sides) && !all(sides)
    @test step_leroy_shock!(sh, ps, 0.25; bc = LeroyBoundary(Xoshiro(5); bath...)) === sh
    check_particles(ps, rows)
    energy, down = closure === :energy, (0.5, 3.0, pressure...)
    expected = advanced(g, ps, before.B, before.pe, PARAMETERS, 0.25, 2; energy, down)
    check_state(g, sh, expected)
end

@testset "A recycled ion flies for the unused time after either exit" begin
    g, sh, ps = ready(Float64, 1; closure = :energy)
    rows = moved(g, ps, state(g, sh), 0.25)
    starts = copy(ps.x[1])
    control = deepcopy(ps)
    bath = (; V1 = 2.0, vthi = 0.3, V2 = 0.5, vth2 = 0.4, B_down = 3, p_up = 0.5)
    bc = LeroyBoundary(Xoshiro(5); bath...)
    old = deepcopy(bc)
    step_leroy_shock!(deepcopy(sh), control, 0.25; bc = old)
    step_leroy_shock!(sh, ps, 0.25; bc, reinjection = :remaining_drift)
    @test ps.v == control.v && ps.weight == control.weight && ps.id == control.id
    @test old.rng == bc.rng
    exits, entries = Set{Int}(), Set{Int}()
    for (i, row) in enumerate(rows)
        if 0 <= row.x[1] <= 2
            @test ps.x[1][i] == control.x[1][i]
        else
            face = row.x[1] < 0 ? 0 : 2
            arrival = ps.v[1][i] < 0 ? 2 : 0
            push!(exits, face)
            push!(entries, arrival)
            elapsed = (face - starts[i]) / row.v[1]
            expected = arrival + (0.25 - elapsed) * ps.v[1][i]
            @test ps.x[1][i] ≈ expected atol = 1e-14
        end
    end
    @test exits == entries == Set((0, 2))
end

@testset "A cold stream remains uniform through a full transit ($T)" for T in (Float32, Float64)
    sh = PerpShock(9, T(2); Te = 0, η = 0, τ = 0, closure = :energy)
    ps = ParticleSet{1,T}(128)
    ps.weight .= T(1 / 64)
    ps.x[1] .= ((1:128) .- 0.5) ./ 64
    ps.v[1] .= -2
    init_shock!(sh, ps)
    initial = copy(ps.x[1])
    bath = (; V1 = 2, vthi = 0, V2 = 2, vth2 = 0, B_down = 1, pe_down = 0, p_up = 1)
    bc = LeroyBoundary(Xoshiro(1); bath...)
    control = deepcopy(sh)
    step_leroy_shock!(control, deepcopy(ps), 1 / 16; bc = deepcopy(bc), fixed_states = :both)
    # In the historical placement all eight incoming ions deposit at the
    # same distance ε from the right face. The first excess is d(d−2ε)/dx².
    @test control.n[end] ≈ 1 + 0.125 * (0.125 - 4e-6) / 0.25^2 atol = 16eps(T)
    for _ = 1:16
        step_leroy_shock!(sh, ps, 1 / 16; bc, fixed_states = :both, reinjection = :remaining_drift)
        @test maximum(abs, sh.n .- 1) <= 16eps(T)
    end
    @test ps.x[1] ≈ initial rtol = 16eps(T)
    @test all(==(-2), ps.v[1])
end

@testset "A subnormal flight time still resolves the new marker position" begin
    L = 0.125f0
    sh = PerpShock(5, L; Te = 0, η = 0, τ = 0, B0 = 0)
    ps = ParticleSet{1,Float32}(1)
    old, speed, dt = ldexp(1.5f0, 120), ldexp(1.0f0, 126), 2floatmin(Float32)
    x = prevfloat(old * dt)
    ps.x[1][1], ps.v[1][1], ps.weight[1] = x, -old, 0
    init_shock!(sh, ps)
    bc = LeroyBoundary(Xoshiro(5); V1 = speed, vthi = 0, V2 = 1, vth2 = 0, B_down = 0, p_up = 1)
    step_leroy_shock!(sh, ps, dt; bc, reinjection = :remaining_drift)
    # The rounded Float32 quotient loses one quarter of the displacement.
    expected = Float32(Float64(L) - Float64(old * dt - x) * speed / old)
    @test L - (old * dt - x) / old * speed != expected
    @test only(ps.x[1]) == expected
end

@testset "Shock crossings before endpoint rounding, D=$D, $T" for D = 1:3, T in (Float32, Float64)
    # The product rounds to one, but its exact excess over one makes
    # the first ion turn and the second leave after reflection.
    dt, speed = prevfloat(T(2)), nextfloat(T(0.5))
    excess = Rational{BigInt}(dt) * Rational{BigInt}(speed) - 1
    @test dt * speed == 1 && excess > 0
    sh = shock(T, SIZES[1:D], (1, 3, 4)[1:D]; Te = 0, B0 = 0, τ = 0, η = 0)
    ps = ParticleSet{D,T}(5)
    ps.x[1] .= (1, 0, prevfloat(one(T)), 0, 1)
    ps.v[1] .= (-speed, -speed, 3eps(T) / 8, speed, 0)
    ps.tag .= 11:15
    start!(sh, ps)
    take_step!(sh, ps, dt)
    @test ps.id == [1, 5] && ps.tag == [11, 15]
    @test ps.x[1] == [T(excess), 1] && ps.v[1] == [speed, 0]

    # Endpoints exactly at zero and at ±L are not beyond the faces.
    ps = ParticleSet{D,T}(3)
    ps.x[1] .= (1, 0, 0)
    ps.v[1] .= (-1, -1, 1)
    start!(sh, ps)
    take_step!(sh, ps, 1)
    @test ps.x[1] == [0, 1, 1] && ps.v[1] == [-1, 1, 1]
end

@testset "Leroy exits and arrival times at the upstream face ($T)" for T in (Float32, Float64)
    function flight(x, v, a)
        sh = PerpShock(5, one(T); Te = 0, B0 = 0, τ = 0, η = 0)
        ps = ParticleSet{1,T}(1)
        ps.x[1][1], ps.v[1][1] = x, v
        init_shock!(sh, ps)
        bc = LeroyBoundary(Xoshiro(5); V1 = a, vthi = 0, V2 = 1, vth2 = 0, B_down = 0, p_up = 1)
        return sh, ps, bc
    end
    advance!(sh, ps, bc) = step_leroy_shock!(sh, ps, 1; bc, reinjection = :remaining_drift)
    # The first exit leaves 1/3 of the drift. A marker starting on the
    # face and moving outwards leaves the full drift to its replacement.
    for (x, v, a, expected) in (
        (prevfloat(one(T)), 3eps(T) / 4, 1, T(2 // 3)),
        (one(T), 5eps(T) / 4, 0.5, T(0.5)),
        (one(T), eps(T) / 4, 1, zero(T)),
    )
        sh, ps, bc = flight(x, v, a)
        advance!(sh, ps, bc)
        @test only(ps.x[1]) == expected && only(ps.v[1]) == -a
        @test bc.rng != Xoshiro(5)
    end
    sh, ps, bc = flight(prevfloat(one(T)), eps(T) / 2, 1)
    advance!(sh, ps, bc)
    @test bc.rng == Xoshiro(5) && only(ps.x[1]) == 1

    sh, ps, bc = flight(one(T), 5eps(T) / 4, 1.125)
    check_rejected(() -> advance!(sh, ps, bc), "crosses the box again", sh, ps, bc)
    bc.V1 = 0.5
    advance!(sh, ps, bc)
    @test only(ps.x[1]) == 0.5 && only(ps.v[1]) == -0.5

    # A full return flight can round back to one box length even
    # when the incoming speed carries the particle strictly farther.
    dt, speed = prevfloat(T(2)), nextfloat(T(0.5))
    sh, ps, bc = flight(zero(T), -one(T), speed)
    retry!() = step_leroy_shock!(sh, ps, dt; bc, reinjection = :remaining_drift)
    check_rejected(retry!, "crosses the box again", sh, ps, bc)
end

@testset "Inlet flight uses the sampled age before rounding ($T)" for T in (Float32, Float64)
    dt, speed = prevfloat(T(2)), nextfloat(T(0.5))
    rng = Xoshiro(1)
    fraction = rand(rng, T)
    randn(rng, T)
    randn(rng, T)
    distance = prod(Rational{BigInt}.((dt, speed, fraction)))
    @test distance > fraction == speed * dt * fraction
    for L in (fraction, fraction / 2)
        sh = PerpShock(5, L; Te = 0, B0 = 0, τ = 0, η = 0)
        ps = ParticleSet{1,T}(0)
        init_shock!(sh, ps)
        injector = ShockInjector(Xoshiro(1); drift = speed, vthi = 0, weight = 1)
        step_shock!(sh, ps, dt; injector)
        @test injector.rng == rng && injector.nextid[] == 2
        if L == fraction
            @test only(ps.x[1]) == T(distance - Rational{BigInt}(L)) && only(ps.v[1]) == speed
        else
            @test isempty(ps.id)
        end
    end
end

@testset "A second crossing rejects the entire Leroy transaction" begin
    sh = PerpShock(5, 2.0; Te = 0, η = 0, τ = 0, B0 = 0)
    ps = ParticleSet{1,Float64}(1)
    ps.x[1][1], ps.v[1][1] = 0.125, -1
    init_shock!(sh, ps)
    bc = LeroyBoundary(Xoshiro(5); V1 = 20, vthi = 0, V2 = 1, vth2 = 0, B_down = 0, p_up = 1)
    attempt(mode) = step_leroy_shock!(sh, ps, 0.25; bc, reinjection = mode)
    check_rejected(() -> attempt(:remaining_drift), "crosses the box again", sh, ps, bc)
    check_rejected(() -> attempt(:invalid), "reinjection must be", sh, ps, bc)
    ps.x[1][1] = -0.1
    @test_throws "inside the domain" attempt(:remaining_drift)
    @test bc.rng == Xoshiro(5)
end

@testset "Leroy checkpoints bind the bath, fields and placement policy" begin
    function fresh(rng = Xoshiro(5))
        _, sh, ps = ready(Float64, 1; closure = :energy)
        bc = LeroyBoundary(
            rng;
            V1 = 2,
            vthi = 0.3,
            V2 = 0.5,
            vth2 = 0.4,
            B_down = 3,
            p_up = 0.5,
            pe_down = 2.5,
        )
        return sh, ps, bc
    end
    check_restart(
        fresh,
        (sh, ps, bc) -> step_leroy_shock!(sh, ps, 0.25; bc);
        refused = [
            "unsupported Leroy checkpoint schema" => s -> merge(s, (; schema = 0)),
            "configuration" =>
                s -> merge(s, (; config = merge(s.config, (; placement_version = 2)))),
            "force are inconsistent" => s -> (s.fields.Ex[1] += 1; s),
            "invalid Leroy checkpoint" => s -> (s.particles.x[1][1] = -1; s),
            "arrays must be independent" =>
                s -> merge(s, (; fields = merge(s.fields, (; Ey = s.fields.Ex)))),
            "RNG algorithm" => s -> merge(s, (; rng = MersenneTwister(1))),
        ],
    )
    in_directory() do dir
        dt = 1 / 8
        options = (; NB = 3, fixed_states = :both, reinjection = :remaining_drift)
        sh, ps, bc = fresh(MersenneTwister(4))
        advance(a, b, c) = step_leroy_shock!(a, b, dt; bc = c, options...)
        advance(sh, ps, bc)
        raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, sh, ps, bc; dt, options...)
        archive_run(archive, sh, ps, bc; dt, options..., rng_seed = 4)
        record = load_archive(archive).state
        @test record.config.placement_version == 2
        @test record.config.reinjection === :remaining_drift
        @test record.rng == bc.rng
        advance(sh, ps, bc)
        expected = contents(H._shock_physical(sh), ps, bc)
        for (restore!, file) in ((load_checkpoint!, raw), (load_archive!, archive))
            other, _, bath = fresh(MersenneTwister(9))
            particles = ParticleSet{1,Float64}(0)
            before = contents(H._shock_physical(other), particles, bath)
            load(; kwargs...) = restore!(other, particles, bath, file; kwargs...)
            check_inputs(
                "configuration" => () -> load(; dt, NB = 3, fixed_states = :both),
                "configuration" => () -> load(; dt = dt / 2, options...),
                "configuration" => () -> load(; dt, options..., fixed_states = :magnetic),
            )
            @test isempty(differences(contents(H._shock_physical(other), particles, bath), before))
            @test load(; dt, options...) === other
            advance(other, particles, bath)
            @test isempty(
                differences(contents(H._shock_physical(other), particles, bath), expected),
            )
        end
        prior = read(raw)
        sh.Ex[1] += 1
        @test_throws "inconsistent" save_checkpoint(raw, sh, ps, bc; dt, options...)
        @test read(raw) == prior
    end
end

@testset "Prescribed Leroy traces at every stage ($T, $mode)" for T in (Float32, Float64),
    mode in (:magnetic, :pressure, :both)

    g, sh, ps = ready(T, 1; closure = :energy)
    bath = (; V1 = 2, vthi = 0.3, V2 = 0.5, vth2 = 0.4, B_down = 3, p_up = 0.5, pe_down = 2.5)
    bc = LeroyBoundary(Xoshiro(5); bath...)
    # Start away from both prescribed states. The very first kick sees the
    # replacement at both faces, including its effect on neighbouring nodes.
    ps.x[1] .= range(T(0.1), T(1.9); length = length(ps.weight))
    init_shock!(sh, ps)
    (; B, pe) = state(g, sh)
    n, u = moments(g, ps, PARAMETERS)
    fixed_B, fixed_pe = mode != :pressure, mode != :magnetic
    fixed_B && (B[3][[1, end]] .= (3.0, PARAMETERS.B0))
    fixed_pe && (pe[[1, end]] .= (2.5, PARAMETERS.Te))
    dt = 1 / 64
    rows = moved(g, ps, (; B, E = ohm(g, n, u, B, pe, PARAMETERS)), dt)
    @test all(r -> 0 < r.x[1] < 2, rows)
    @test step_leroy_shock!(sh, ps, dt; NB = 3, bc, fixed_states = mode) === sh
    check_particles(ps, rows)
    density, flow = moments(g, ps, PARAMETERS)
    function magnetic_rate(field)
        rate = field_rate(g, flow, field, PARAMETERS; down = (0.5, 3.0))
        fixed_B && (rate[3][[1, end]] .= 0)
        return rate
    end
    for _ = 1:3
        B = runge_kutta(magnetic_rate, B, dt / 3)
        rate(p) = (pressure_rate(g, flow, B, only(p), PARAMETERS),)
        pe = only(runge_kutta(rate, (pe,), dt / 3))
        pe = max.(pe, PARAMETERS.nfloor * PARAMETERS.Te)
        pe[1] = 2.5
        pe[end] = PARAMETERS.Te * (fixed_pe ? 1.0 : density[end]^PARAMETERS.γe)
    end
    E = ohm(g, density, flow, B, pe, PARAMETERS)
    check_state(g, sh, (; n = density, u = flow, B, pe, E))
    fixed_B && @test (sh.Bz[1], sh.Bz[end]) == (T(3), sh.B0)
    fixed_pe && @test (sh.pe[1], sh.pe[end]) == (T(2.5), sh.Te)
end

@testset "Rejected prescribed traces do not change the opening force or consume bath draws" begin
    g, sh, ps = ready(Float64, 1; closure = :energy)
    bath = (; V1 = 2, vthi = 0.3, V2 = 0.5, vth2 = 0.4, B_down = 3, p_up = 0.5)
    bc = LeroyBoundary(Xoshiro(5); bath...)
    before = contents(state(g, sh), ps)
    step(mode) = step_leroy_shock!(sh, ps, 0.25; bc, fixed_states = mode)
    @test_throws ArgumentError step(:unknown)
    @test_throws ArgumentError step(:both)
    bc.pe_down = 2.5
    sh.closure = :polytropic
    @test_throws ArgumentError step(:pressure)
    sh.closure = :energy
    reference, control, other = deepcopy(sh), deepcopy(ps), deepcopy(bc)
    sh.γe = NaN # the energy equation fails after exits and draws
    @test_throws DomainError step(:both)
    @test isempty(differences(contents(state(g, sh), ps), before))
    @test bc.rng == Xoshiro(5)
    sh.γe = reference.γe
    step(:both)
    step_leroy_shock!(reference, control, 0.25; bc = other, fixed_states = :both)
    @test isempty(differences(contents(state(g, sh), ps), contents(state(g, reference), control)))
    @test bc.rng == other.rng != Xoshiro(5)
end

@testset "New ions enter with the flux of the upstream plasma" begin
    g, sh, ps = ready(Float64, 1)
    # The flux 1.375*2 over 0.25 brings 5.5 ions of weight 0.125, and the half ion is kept.
    options = (n0 = 1.375, drift = 2, vthi = 0, ut = (0.3, -0.4), σt = 0, weight = 0.125)
    injector = ShockInjector(Xoshiro(1); options..., first_id = 1000)
    for ids in (1000:1004, 1005:1010)
        inside = length(kept(g, moved(g, ps, state(g, sh), 0.25)))
        step_shock!(sh, ps, 0.25; injector)
        new = inside+1:length(ps.weight)
        @test ps.id[new] == ids
        @test all(==(1), ps.tag[new])
        @test all(==(0.125), ps.weight[new])
        @test all(x -> 1.5 <= x <= 2, ps.x[1][new])
        @test map(v -> unique(v[new]), ps.v) == ([-2], [0.3], [-0.4])
    end
    n, _ = moments(g, ps, PARAMETERS)
    @test sh.n ≈ vec(n) rtol = 1e-13
end

@testset "An arriving ion can reflect and leave in the same step ($T)" for T in (Float32, Float64)
    sh = PerpShock(9, T(1); Te = 0, η = 0, τ = 0, B0 = 0)
    ps = ParticleSet{1,T}(2)
    ps.x[1] .= (0.25, 0.75)
    ps.v[1] .= (-4, 4)
    init_shock!(sh, ps)
    injector = ShockInjector(Xoshiro(1); drift = 20, vthi = 0, weight = 0.125)
    # The two old ions reflect and depart, respectively. The inflow samples
    # twenty flights of length up to 2.5, with two transverse draws per birth.
    rng = Xoshiro(1)
    lengths = map(1:20) do _
        distance = T(2.5) * rand(rng, T)
        randn(rng, T)
        randn(rng, T)
        distance
    end
    @test any(<(1), lengths) && any(d -> 1 < d < 2, lengths) && any(>(2), lengths)
    kept = findall(<=(2), lengths)
    step_shock!(sh, ps, 1 / 8; injector)
    @test injector.rng == rng && injector.nextid[] == 23 && injector.acc[] == 0
    @test ps.id == [1; 2 .+ kept]
    @test ps.x[1] == [T(0.25); abs.(1 .- lengths[kept])]
    @test ps.v[1] == [4; ifelse.(lengths[kept] .> 1, 20, -20)]
    @test ps.tag == [0; fill(1, length(kept))]
    @test ps.weight == [1; fill(0.125, length(kept))]
    @test dot(sh.s.H, sh.n) ≈ sum(ps.weight) rtol = 8eps(T)
    @test dot(sh.s.H, sh.n .* sh.ux) ≈ dot(ps.weight, ps.v[1]) rtol = 8eps(T)
end

@testset "Shock fields and scratch cannot borrow random stream storage" begin
    rng = MersenneTwister(1)
    rand(rng) # The remaining entries of vals hold future draws.
    sh = PerpShock(length(rng.vals), 1.0; Te = 0, η = 0, τ = 0, B0 = 0)
    ps = ParticleSet{1,Float64}(1)
    ps.x[1][1], ps.v[1][1] = 0.25, -4
    init_shock!(sh, ps)
    bc = LeroyBoundary(rng; V1 = 1, vthi = 0.1, V2 = 1, vth2 = 0.1, B_down = 1, p_up = 1)
    original, before = copy(rng), contents(H._shock_physical(sh), ps)
    scratch, sh.wsum = sh.wsum, rng.vals
    sh.τ = NaN # Without the guard, the failed step clears the live cache in deposit.
    @test_throws "shock RNG storage" step_leroy_shock!(sh, ps, 1 / 8; bc)
    @test original == rng && isempty(differences(contents(H._shock_physical(sh), ps), before))
    sh.τ, sh.wsum = 0, scratch

    injector = ShockInjector(rng; drift = 1, vthi = 0, weight = 0.125)
    trial = sh.work.rng = MersenneTwister(2)
    # A copy into the trial stream would overwrite the carried field even
    # before the transaction takes its snapshot.
    field, sh.Bz = sh.Bz, trial.vals
    previous = copy(trial)
    @test_throws "shock RNG storage" step_shock!(sh, ps, 1 / 8; injector)
    @test trial == previous && original == rng && iszero(injector.nextid[])
    sh.Bz = field
    @test step_shock!(sh, ps, 1 / 8; injector) === sh
    @test ps.id == [1, 2]
end

@testset "The inlet reserves ids before departures and retries a rejected step" begin
    g = grid((9,), (8.0,))
    sh = PerpShock(9, 8.0; Te = 0, η = 0, τ = 0, B0 = 0)
    ps = ParticleSet{1,Float64}(2)
    ps.x[1] .= (0.5, 7.99)
    ps.v[1] .= 1
    ps.id[2] = 50
    init_shock!(sh, ps)
    # The ion with the largest id will leave before the first new ion enters.
    source(; options...) =
        ShockInjector(MersenneTwister(2); drift = 1, vthi = 0, weight = 0.125, options...)
    before = contents(state(g, sh), ps)
    for injector in (source(; first_id = 50), source(; first_id = typemax(UInt64)), source())
        iszero(injector.nextid[]) && (injector.ut = (Inf, 0.0))
        rng, cursor = copy(injector.rng), injector.nextid[]
        @test_throws ArgumentError step_shock!(sh, ps, 0.125; injector)
        @test isempty(differences(contents(state(g, sh), ps), before))
        @test injector.rng == rng && (injector.acc[], injector.nextid[]) == (0, cursor)
    end

    injector = source()
    reference, control, other = deepcopy(sh), deepcopy(ps), source()
    # The field solve can fail after the particle push, exit, draw and redeposit.
    fail!(sh, Bz) = error("failed field solve")
    @test_throws "failed field solve" H._step_shock!(fail!, sh, ps, 0.125; NB = 2, injector)
    @test isempty(differences(contents(state(g, sh), ps), before))
    @test injector.rng == other.rng && (injector.acc[], injector.nextid[]) == (0, 0)
    for ids in ([1, 51], [1, 51, 52])
        step_shock!(sh, ps, 0.125; injector)
        step_shock!(reference, control, 0.125; injector = other)
        @test ps.id == ids && injector.nextid[] == last(ids) + 1
        @test isempty(
            differences(contents(state(g, sh), ps), contents(state(g, reference), control)),
        )
        @test injector.rng == other.rng
    end
end

@testset "Leroy baths use shock precision and preserve draws on rejection" begin
    g, sh, ps = ready(Float32, 1; closure = :energy)
    bath(T) = LeroyBoundary(
        Xoshiro(5);
        V1 = T(2),
        vthi = T(0.25),
        V2 = T(0.5),
        vth2 = T(0.5),
        B_down = T(3),
        p_up = T(0.5),
        pe_down = T(2.5),
    )
    bc, other = bath(Float64), bath(Float32)
    reference, control = deepcopy(sh), deepcopy(ps)
    before = contents(state(g, sh), ps)
    bc.B_down = floatmax()
    @test_throws ArgumentError step_leroy_shock!(sh, ps, 0.25; bc)
    bc.B_down = 3
    @test isempty(differences(contents(state(g, sh), ps), before))
    sh.τ = NaN
    @test_throws DomainError step_leroy_shock!(sh, ps, 0.25; bc)
    @test isempty(differences(contents(state(g, sh), ps), before))
    @test bc.rng == other.rng
    sh.τ = reference.τ
    step_leroy_shock!(sh, ps, 0.25; bc)
    step_leroy_shock!(reference, control, 0.25; bc = other)
    @test isempty(differences(contents(state(g, sh), ps), contents(state(g, reference), control)))
    @test bc.rng == other.rng != Xoshiro(5)
end

@testset "Bad storage is rejected before a push or deposit in $D dimensions" for D = 1:3
    g, sh, ps = ready(Float64, D)
    deposit! = (deposit_moments!, deposit_moments2d!, deposit_moments3d!)[D]
    pop!(ps.v[2])
    before = contents(state(g, sh), ps)
    @test_throws ArgumentError take_step!(sh, ps, 0.25)
    @test_throws ArgumentError deposit!(sh, ps)
    @test isempty(differences(contents(state(g, sh), ps), before))
    ps.v = (ps.v[1], ps.v[1], ps.v[3])
    before = contents(state(g, sh), ps)
    @test_throws ArgumentError take_step!(sh, ps, 0.25)
    @test isempty(differences(contents(state(g, sh), ps), before))

    g, sh, ps = ready(Float64, D)
    fixed = ParticleSet{D,Float64}(ps.x, ps.v, ps.weight, ps.id, view(ps.tag, :), ps.q, ps.m)
    before = contents(state(g, sh), ps)
    @test_throws "cannot resize" take_step!(sh, fixed, 0.25)
    @test isempty(differences(contents(state(g, sh), ps), before))
    @test take_step!(sh, fixed, 0.0) === sh
end

# A very fast ion in a very short step. The rotation by the angle atan(8/15) overflows in
# between, but the final velocity does not.
@testset "A step close to the largest velocities in $D dimensions" for D = 1:3
    lengths = (16.0, 3.0, 1.7)[1:D]
    large, dt = floatmax(), 0x1p-1021
    for recycled in (D == 1 ? (false, true) : (false,))
        sh, ps = shock(Float64, SIZES[1:D], lengths), ions(Float64, lengths, 1; seed = 1)
        foreach(a -> fill!(a, 1), ps.x)
        foreach((a, value) -> fill!(a, value), ps.v, (0.97large, 0.194large, 0))
        fill!(D == 3 ? sh.B[3] : sh.Bz, 0x1p1020)
        fill!(ps.weight, 0) # Its current would overflow.
        if recycled
            bath = (V1 = 1, vthi = 0, V2 = 1, vth2 = 0, B_down = 1, p_up = 1)
            step_leroy_shock!(sh, ps, dt; bc = LeroyBoundary(Xoshiro(1); bath...))
        else
            take_step!(sh, ps, dt)
        end
        cosine, sine = 15 / 17, 8 / 17
        v = (cosine * 0.97 + sine * 0.194, cosine * 0.194 - sine * 0.97, 0) .* large
        @test collect(map(only, ps.v) ./ large) ≈ collect(v ./ large) rtol = 1e-14
        @test only(ps.x[1]) ≈ 1 + dt * v[1] rtol = 1e-14
        D == 1 || @test only(ps.x[2]) ≈ mod(1 + dt * v[2], 3) rtol = 1e-13
    end
end

# RK4 multiplies a wave that is damped by z in a substep by 1 - z + z²/2 - z³/6 + z⁴/24, which is
# larger than one above z = 2.7853.
@testset "Substeps in which diffusion is unstable are refused in $D dimensions" for D = 1:3
    # Damping rate of the shortest wave with η = 1. The mesh has the spacing 1/2 along x, where the
    # 3D model takes two central differences, and one wave fits along y and z.
    rate = (16, 16 + (2pi / 3)^2, 4 + (2pi / 3)^2 + (2pi / 1.7)^2)[D]
    largest(η, NB) = 2.785 * NB / (η * rate)
    name = ("step_shock!", "step_shock2d!", "step_shock3d!")[D]
    for NB in (1, 3)
        g, sh, ps = ready(Float64, D; η = 0.7, count = 2)
        old, dt = contents(state(g, sh), ps), largest(0.7, NB)
        check_inputs("$name damps the shortest wave" => () -> take_step!(sh, ps, 1.001dt; NB))
        @test isempty(differences(contents(state(g, sh), ps), old))
        @test take_step!(sh, ps, 0.999dt; NB) === sh
    end
end

# The electrons conduct heat only with their energy equation.
@testset "Heat that diffuses faster than the field limits the substep ($closure)" for closure in
                                                                                      CLOSURES
    _, sh, ps = ready(Float64, 1; η = 0.1, κe = 0.7, count = 2, closure)
    largest = 2.785 * 2 / ((closure === :energy ? 0.7 : 0.1) * 16)
    bath = (V1 = 1, vthi = 0, V2 = 1, vth2 = 0, B_down = 1, p_up = 1)
    attempt(dt) = step_leroy_shock!(sh, ps, dt; bc = LeroyBoundary(Xoshiro(1); bath...))
    check_inputs("step_leroy_shock! damps the shortest wave" => () -> attempt(1.001largest))
    @test attempt(0.999largest) === sh
end

@testset "The electron pressure keeps its accuracy at extreme densities" begin
    for D = 1:3, density in (0x1p600, 0x1p-600)
        sh = shock(Float64, SIZES[1:D], LENGTHS[1:D]; Te = 1 / density, γe = 2)
        fill!(sh.n, density)
        (compute_E!, compute_E2d!, compute_E3d!)[D](sh)
        @test all(==(density), sh.pe)
        fill!(sh.n, -1)
        sh.γe = 1.5
        @test_throws DomainError (compute_E!, compute_E2d!, compute_E3d!)[D](sh)
    end
end

@testset "A uniform load has the weight of its density" begin
    @test shock_density_weight(3, 2, 4) == 1.5
    @test shock2d_density_weight(3, 2, 5, 4) == 7.5
    @test shock3d_density_weight(3, 2, 5, 7, 4) == 52.5
end

@testset "Invalid models, weights and steps are rejected" begin
    build(D, lengths = LENGTHS[1:D]; options...) =
        () -> shock(Float64, SIZES[1:D], lengths; options...)
    for D = 1:3
        check_inputs(
            "Lx must be finite and positive" => build(D, (0, 1, 1)[1:D]),
            "Te must be finite and non-negative" => build(D; Te = -1),
            "γ must be finite and > 1" => build(D; γe = 1),
            "η must be finite and non-negative" => build(D; η = -1),
            "τ must be finite" => build(D; τ = NaN),
            "B0 must be finite" => build(D; B0 = NaN),
            "nfloor must be finite and positive" => build(D; nfloor = 0),
        )
        g, sh, ps = ready(Float64, D; count = 2)
        name = ("step_shock!", "step_shock2d!", "step_shock3d!")[D]
        old = contents(state(g, sh), ps)
        check_inputs(
            "$name requires NB >= 1" => () -> take_step!(sh, ps, 0.1; NB = 0),
            "NB must fit in Int" => () -> take_step!(sh, ps, 0.1; NB = big(typemax(Int)) + 1),
            "nonzero dt must survive conversion" => () -> take_step!(sh, ps, big"1e-400"),
            "$name requires finite dt" => () -> take_step!(sh, ps, Inf),
            "$name requires nonnegative dt" => () -> take_step!(sh, ps, -0.1),
        )
        @test isempty(differences(contents(state(g, sh), ps), old))
    end
    weight(D, n0, lengths, count) =
        () -> (shock_density_weight, shock2d_density_weight, shock3d_density_weight)[D](
            n0,
            lengths...,
            count,
        )
    _, idle, pair = ready(Float64, 1; count = 2)
    bath(p_up; options...) =
        LeroyBoundary(Xoshiro(1); V1 = 1, vthi = 1, V2 = 1, vth2 = 1, B_down = 1, p_up, options...)
    injector(; options...) =
        () -> ShockInjector(Xoshiro(1); drift = 1, vthi = 1, weight = 1, options...)
    check_inputs(
        "Ly must be finite and positive" => build(2, (1, 0)),
        "Ly must be finite and positive" => build(3, (1, 0, 1)),
        "Lz must be finite and positive" => build(3, (1, 1, 0)),
        "nx must be a positive integer" => () -> PerpShock3D(0, 1, 1, 1.0, 1.0, 1.0),
        "ny must be a positive integer" => () -> PerpShock3D(3, 0, 1, 1.0, 1.0, 1.0),
        "nz must be a positive integer" => () -> PerpShock3D(3, 1, 0, 1.0, 1.0, 1.0),
        "closure must be :polytropic or :energy" => build(1; closure = :isothermal),
        "κe must be finite and non-negative" => build(1; κe = -1),
        "n0 must be finite and non-negative" => weight(1, -1, (1,), 1),
        "Lx must be finite and positive" => weight(1, 1, (0,), 1),
        "N must be a positive integer" => weight(1, 1, (1,), 0),
        "n0 must be finite and non-negative" => weight(2, Inf, (1, 1), 1),
        "Lx must be finite and positive" => weight(2, 1, (0, 1), 1),
        "Ly must be finite and positive" => weight(2, 1, (1, Inf), 1),
        "Np must be a positive integer" => weight(2, 1, (1, 1), 0),
        "n0 must be finite and non-negative" => weight(3, -1, (1, 1, 1), 1),
        "Lx must be finite and positive" => weight(3, 1, (0, 1, 1), 1),
        "Ly must be finite and positive" => weight(3, 1, (1, 0, 1), 1),
        "Lz must be finite and positive" => weight(3, 1, (1, 1, 0), 1),
        "Np must be a positive integer" => weight(3, 1, (1, 1, 1), 0),
        "n0 must be finite and non-negative" => injector(; n0 = -1),
        "drift must be finite" => injector(; drift = NaN),
        "vthi must be finite and non-negative" => injector(; vthi = -1),
        "σt must be finite and non-negative" => injector(; σt = -1),
        "weight must be finite and positive" => injector(; weight = 0),
        "first_id must be ≥ 1" => injector(; first_id = 0),
        "first_id must fit in UInt64" => injector(; first_id = big(typemax(UInt64)) + 1),
        "ut[1] must be finite" => injector(; ut = (Inf, 0.0)),
        "p_up must be in [0,1]" => () -> bath(-0.1),
        "p_up must be in [0,1]" => () -> bath(1.1),
        "pe_down must be finite and non-negative" => () -> bath(1; pe_down = -1),
        "step_leroy_shock! requires finite dt" =>
            () -> step_leroy_shock!(idle, pair, NaN; bc = bath(1)),
    )
end
