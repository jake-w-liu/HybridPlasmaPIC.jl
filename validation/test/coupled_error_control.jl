module CoupledErrorControlTests
using HybridPlasmaPIC, Test
include(joinpath(@__DIR__, "..", "50_coupled_error_control", "run.jl"))

# Particles of one species as the reference reads them.
particles(q, m, x, v, weight) = (; q, m, x, v, weight = fill(weight, size(x, 1)))
function motion(species, E, B, duration, steps; spline = _spline(CIC()), options...)
    n, L = (size(E, 1),), (1.0,)
    plasma = _periodic_plasma(species, n, L, spline; relativistic = false, options...)
    rows(f) = reduce(vcat, map(f, species))
    return _continuous_motion(plasma, (rows(s -> s.x), rows(s -> s.v), E, B), duration, steps)
end

@testset "The reference has the exact motion of simple plasmas" begin
    # Electrons on each node oscillate together across the box. The density and the squared
    # charge are one, so u'' = -u with u' = -E.
    nodes, uniform = reshape(0:1/4:3/4, :, 1), [zeros(4) ones(4) zeros(4)]
    cold = [particles(-1.0, 1.0, nodes, zeros(4, 3), 1 / 4)]
    push!(cold, particles(1.0, 1e30, nodes, zeros(4, 3), 1 / 4))
    x, v, E, B = motion(cold, uniform, zeros(4, 3), 1.0, 64)
    @test v[1:4, 2] ≈ fill(-sin(1), 4) rtol = 1e-8
    @test E ≈ cos(1) .* uniform rtol = 1e-8
    @test x[1:4, :] ≈ nodes rtol = 1e-14
    @test B ≈ zeros(4, 3) atol = 1e-14

    # A particle without weight circles in a uniform field, also with the factor of relativity.
    B = [zeros(4, 2) fill(2.0, 4)]
    light = [particles(1.0, 1.0, [0.5;;], [0.6 0.0 0.0], 0.0)]
    for (relativistic, angle) in ((false, 2.0), (true, 1.6))
        x, v, _, _ = motion(light, zeros(4, 3), B, 1.0, 256; relativistic)
        @test v ≈ 0.6 .* [cos(angle) -sin(angle) 0] rtol = 1e-8
        @test x ≈ [0.5 + 0.6 * sin(angle) / angle;;] rtol = 1e-8
    end

    # A wave in vacuum on eight nodes. It returns after one period.
    phase = 2π .* (0:7) ./ 8
    E, B = [zeros(8) sin.(phase) zeros(8)], [zeros(8, 2) sin.(phase)]
    _, _, later, _ = motion(light, E, B, 1 / 4, 256)
    @test later[:, 2] ≈ sin.(phase .- π / 2) atol = 1e-8
    _, _, later, field = motion(light, E, B, 1.0, 256)
    @test [later field] ≈ [E B] rtol = 1e-7
end

@testset "Short periodic axes collect every image" begin
    # The same node receives two weights on opposite sides of a tracer.
    # Renormalizing the nearest image would still give the wrong force.
    for (shape, x, wanted) in (
        (CIC(), 1 / 2, [1.0]),
        (TSC(), 0.0, [3 / 4, 1 / 4]),
        (PCS(), 1 / 2, [1.0]),
        (PCS(), 0.0, [2 / 3, 1 / 3]),
        (PCS(), 1 / 6, [23 / 48, 23 / 48, 1 / 24]),
    )
        n = length(wanted)
        tracer = [particles(1.0, 1.0, [x;;], zeros(1, 3), 0.0)]
        spline = _spline(shape)
        plasma = _periodic_plasma(tracer, (n,), (1.0,), spline; relativistic = false)
        for turns in (-2, 0, 1)
            @test vec(_shares(plasma, [x + turns;;], nothing)) ≈ wanted atol = 16eps()
        end
        # With unit transverse field and q/m = 1, v_y = t at any x.
        E = [zeros(n) ones(n) zeros(n)]
        _, v, _, _ = motion(tracer, E, zeros(n, 3), 1 / 16, 2; spline)
        @test v[1, 2] ≈ 1 / 16 atol = 16eps()
    end

    box = only(_coupled_names("box_pcs"))
    icn = only(_coupled_names("icn_box_pcs"))
    case = _COUPLED_PROFILES[box]
    @test _COUPLED_PROFILES[icn] == (; case..., pair = :projected_euler_heun_icn_v1)
    plasma = _periodic_plasma(
        _coupled_species(case),
        case.n,
        case.L,
        _spline(case.shape);
        relativistic = case.relativistic,
    )
    # At half a cell along each axis, the last two weights coincide
    # on the two three-cell axes. The four-cell axis has no overlap.
    a, b = [23, 23, 1, 1] ./ 48, [23, 23, 2] ./ 48
    expected = [u * v * w for u in a, v in b, w in b]
    @test vec(_shares(plasma, fill(1 / 8, 1, 3), nothing)) ≈ vec(expected) atol = 16eps()

    # In cell widths this is 3 * 2^59 + 256, one cell past a period.
    # Its spacing in Float64 is wider than the whole three-cell axis.
    far = ldexp(nextfloat(1.5), 60) / 4
    @test _shares(plasma, [0.0 far -far], nothing) == _shares(plasma, [0.0 0.25 -0.25], nothing)
end

@testset "Wrap a finite position before dividing by the cell width" begin
    # Each coordinate is an exact integer multiple of the physical period.
    # The spacing 1/3 is rounded. Dividing first can select another node
    # or overflow even though the wrapped coordinate is exactly zero.
    tracer = [particles(1.0, 1.0, [0.0;;], zeros(1, 3), 0.0)]
    for (shape, expected) in
        ((CIC(), [1.0, 0.0, 0.0]), (TSC(), [3 / 4, 1 / 8, 1 / 8]), (PCS(), [2 / 3, 1 / 6, 1 / 6]))
        plasma = _periodic_plasma(tracer, (3,), (1.0,), _spline(shape); relativistic = false)
        at_zero = _shares(plasma, [0.0;;], nothing)
        @test vec(at_zero) ≈ expected atol = 16eps()
        for x in (2.0^53 + 2, -(2.0^53 + 2), floatmax(Float64), -floatmax(Float64))
            @test _shares(plasma, [x;;], nothing) == at_zero
        end
    end
end

@testset "Periodic products preserve axis order and overlapping images" begin
    # Halfway along a three-cell axis and on nodes of the short axes.
    # The final axis also checks a large exactly representable winding.
    a, b, c = [23, 23, 2] ./ 48, [1, 2] ./ 3, [2 / 3, 1 / 6, 1 / 6]
    for n in ((3, 2), (3, 2, 3), (1, 2, 3))
        L = ntuple(_ -> 1.0, length(n))
        x = reshape([0.5 / n[1], -0.5, floatmax(Float64)][1:length(n)], 1, :)
        tracer = [particles(1.0, 1.0, x, zeros(1, 3), 0.0)]
        plasma = _periodic_plasma(tracer, n, L, _spline(PCS()); relativistic = false)
        first = n[1] == 1 ? [1.0] : a
        last = length(n) == 2 ? [1.0] : c
        expected = [u * v * w for u in first, v in b, w in last]
        @test vec(_shares(plasma, x, nothing)) ≈ vec(expected) atol = 16eps()
        @test size(_shares(plasma, similar(x, 0, length(n)), nothing)) == (0, prod(n))
    end
end

@testset "Markers change their node halfway" begin
    # Two charges with huge masses leave the node 0 of a grid with the spacing 1/4. They reach
    # x = ±1/8 at t = 1/8, and the field of the charge then follows from a central difference.
    pair = [particles(1.0, 1e30, [0.0; 0.0;;], [1.0 0 0; -1.0 0 0], 1 / 4)]
    push!(pair, particles(-2.0, 1e30, [0.0;;], zeros(1, 3), 1 / 4))
    for (duration, density) in
        ((3 / 25, [0, 0, 0, 0]), (1 / 8, [-2, 1, 0, 1]), (13 / 100, [-2, 1, 0, 1]))
        x, _, E, _ = motion(pair, zeros(4, 3), zeros(4, 3), duration, 8; spline = nothing)
        @test vec(x) ≈ [duration, -duration, 0]
        slope = (circshift(density, 1) .- circshift(density, -1)) ./ 4π
        @test E[:, 1] ≈ slope atol = 1e-12
        @test iszero(E[:, 2:3])
    end
end

@testset "Initial NGP ties and the two sides of a cut" begin
    # The alternating field is static and the tracers have no weight. A
    # stationary tie takes the upper node, including across the seam. A
    # moving tracer feels the field on the side it enters, starting at t=0.
    E = [zeros(4) [1, -1, 1, -1] zeros(4)]
    for (cut, upper) in ((1 / 8, -1), (7 / 8, 1))
        for vx in (-1 / 8, 0, 1 / 8)
            tracers = [particles(1.0, 1.0, [cut;;], [vx 0 0], 0.0)]
            x, v, _, _ = motion(tracers, E, zeros(4, 3), 1.0, 4; spline = nothing)
            @test only(x) ≈ cut + vx atol = 16eps()
            @test v[1, 2] ≈ (vx < 0 ? -upper : upper) atol = 16eps()
        end
    end
end

@testset "A crossing and return can share a single reference step" begin
    # The tracer carries no charge density. The transverse Nyquist mode has
    # zero derivative, so both applied fields stay constant. At |x| = 1/8,
    # 3/32 + t(1-t)/4 = 1/8. The tracer spends 1/√2 in the opposite field.
    for sign in (-1, 1)
        x0, v0 = sign * 3 / 32, sign / 4
        tracer = [particles(1.0, 1.0, [x0;;], [v0 0 0], 0.0)]
        E = [fill(-sign / 2, 4) [1, -1, 1, -1] zeros(4)]
        x, v, _, _ = motion(tracer, E, zeros(4, 3), 1.0, 1; spline = nothing)
        # Allow rounding of both 52-bisection event times and three RK4 advances.
        @test only(x) ≈ x0 atol = 128eps()
        @test v[1, 1] ≈ -v0 atol = 128eps()
        @test v[1, 2] ≈ 1 - sqrt(2) atol = 128eps()
    end
end

@testset "The exponent and the cells" begin
    @test _exponent([1, 1 / 2, 1 / 4], [3, 3 / 4, 3 / 16]) ≈ 2
    @test _cells((; n = (8,), L = (1.0,), shape = CIC()), [0.0; 0.2; 1.0;;]) == [0; 1; 0;;]
    @test _cells((; n = (8,), L = (1.0,), shape = TSC()), [0.05; 0.07; 0.95;;]) == [0; 1; 0;;]
end

@testset "Every coupled case compares each state bit" begin
    @test Tuple(only(_coupled_names(string(k))) for k in keys(_COUPLED_CASES)) == _coupled_names("")
    @test_throws ArgumentError _coupled_case("unknown")
    @test_throws ArgumentError _coupled_case("icn_line_ngp")
    ngp = only(_coupled_names("event_line_ngp"))
    @test _COUPLED_PROFILES[ngp] ==
          (; _COUPLED_CASES.line_ngp..., event_growth = :recover_horizon_v1)
    for (name, original) in pairs(_COUPLED_CASES)
        original.shape isa NGP && continue
        alternate = only(_coupled_names("icn_$name"))
        @test _COUPLED_PROFILES[alternate] == (; original..., pair = :projected_euler_heun_icn_v1)
    end
    st, species = _coupled_model(_COUPLED_CASES.plane_tsc, 1 / 16)
    field = st.E[3]
    i = length(field) ÷ 2
    field[i] = 0.0
    original = _state_bits(st, species)
    field[i] = -0.0
    @test _state_bits(st, species) != original
    field[i] = 0.0
    for values in (st.J..., st.rho_n, st.rho_np1)
        saved = values[1]
        values[1] = nextfloat(saved)
        @test _state_bits(st, species) != original
        values[1] = saved
    end
    @test _state_bits(st, species) == original
    # Each of the four blocks contributes its own mean squared error.
    @test _root_mean_square((ones(1), ones(2), ones(3), ones(4))) == 2
    last(species).v[2][end] = nextfloat(last(species).v[2][end])
    @test _state_bits(st, species) != original
end

@testset "Continuation comparison checks every stored field" begin
    record = (clock = (next_h = 1 // big(3),), owners = [1, 3], work = [(E = [0.0],)])
    @test _coupled_difference(record, deepcopy(record)) === nothing
    changed = deepcopy(record)
    changed.work[1].E[1] = -0.0
    @test occursin(".work[1].E[1]", _coupled_difference(record, changed))
    changed = deepcopy(record)
    changed.owners[1] += 1
    @test occursin(".owners[1]", _coupled_difference(record, changed))
    other = (; record..., clock = (next_h = 1 // big(4),))
    @test occursin(".clock.next_h", _coupled_difference(record, other))
    @test _coupled_difference([1], [1, 2]) !== nothing
    @test _coupled_difference([1], [1.0]) !== nothing
end

@testset "A short run completes every check" begin
    setting = (
        duration = 1 / 16,
        steps = [1 / 16, 1 / 32],
        tolerances = [2.0^-10, 2.0^-12],
        observed = 2.0^-10,
        reference_steps = 64,
    )
    names = (:line_cic, :plane_pcs, :line_ngp)
    mktempdir() do directory
        results = case_50_coupled_error_control(directory; setting, names)
        @test length(results) == 3 * 3 + 2 * 4 + 3
        @test allunique(result.metric for result in results)
        # Files continue with the same bits in a new process.
        processes = filter(result -> endswith(result.metric, "new_process"), results)
        @test length(processes) == 3 && all(result -> result.error == 0, processes)
        files = map(part -> "50_coupled_error_control$part.csv", ("", "_intervals", "_sweeps"))
        @test Set(readdir(directory)) == Set(files)
    end
end
end
