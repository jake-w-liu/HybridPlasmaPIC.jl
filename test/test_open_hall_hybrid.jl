using LinearAlgebra
using Test
using Random
using HybridPlasmaPIC

# Float64 only: mixed operators and the open Hall stepper are generic in T.
@testset "Synchronous open Hall essentials" begin
    let T = Float64
        @testset "$T" begin
            op = MixedShockOperators((3, 3), (T(2), T(3)))
            p = ParticleSet{2,T}(prod(op.n))
            for (i, I) in enumerate(CartesianIndices(op.n))
                for d = 1:2
                    p.x[d][i] = op.coordinates[d][I[d]]
                end
                p.weight[i] = op.sbp.H[I[1]] * op.dx[2]
            end
            # Unit inward speed, density 8, face area 3 and dt=1/8 give
            # exactly three births. No old particle moves or exits initially.
            left = OpenHallReservoir(T(8), one(T), zero(T))
            right = OpenHallReservoir(zero(T), zero(T), zero(T))
            species = [p]
            # MersenneTwister restore path; Xoshiro is restored in the limited-heat test.
            rng = MersenneTwister(41)
            st = OpenHallHybrid(
                op,
                HybridModel(IsothermalElectrons(zero(T))),
                species,
                [(left, right)];
                rng,
                max_levels = 0,
                max_births = 3,
                max_particles = 32,
                max_draws = 1024,
            )
            init!(st, species)
            snapshot() = (
                x = map(copy, p.x),
                v = map(copy, p.v),
                weight = copy(p.weight),
                id = copy(p.id),
                tag = copy(p.tag),
                fields = deepcopy(HybridPlasmaPIC._hybrid_field_state(st.fields)),
                time = st.time[],
                step = st.step[],
                last_dt = st.last_dt[],
                alpha = copy(st.alpha),
                next_index = copy(st.next_index),
                elapsed = st.source_elapsed,
                future = rand(deepcopy(st.rng), UInt64, 8),
            )
            initial = snapshot()
            @test step!(st, species, zero(T)) === st
            @test isequal(snapshot(), initial)
            @test_throws ArgumentError step!(st, species, -one(T))
            @test isequal(snapshot(), initial)
            h = T(1 / 8)
            step!(st, species, h)
            @test st.time[] == h && st.step[] == 1 && st.last_dt[] == h
            @test nparticles(p) == prod(op.n) + 3
            @test st.births[1].count == st.last_births[1].count == 3
            @test all(e -> iszero(e.count), st.exits)
            @test st.last_report.births == 3 && st.last_report.exits == 0
            @test 0 < st.last_report.uniform_requests <= st.controls.max_draws
            @test st.next_index[1] == prod(op.n) + 4
            @test all(a -> all(isfinite, a), st.fields.B)
            diagnostics = open_hall_diagnostics(st)
            @test diagnostics.particle_totals.count == nparticles(p)
            @test diagnostics.source.source_elapsed == h
            mktempdir() do directory
                checkpoint = joinpath(directory, "hall.bin")
                archive = joinpath(directory, "hall.run")
                save_checkpoint(checkpoint, st, species)
                saved = snapshot()
                step!(st, species, h)
                @test st.births[1].count == 6 && st.last_births[1].count == 3
                load_checkpoint!(st, species, checkpoint)
                @test isequal(snapshot(), saved)
                archive_run(archive, st, species; rng_seed = 41)
                step!(st, species, h)
                load_archive!(st, species, archive)
                @test isequal(snapshot(), saved)
            end
        end
    end
end

@testset "An open Hall step reuses the previous endpoint's energy terms" begin
    T, H = Float64, HybridPlasmaPIC
    n, per_cell = (5, 4), 2
    op = MixedShockOperators(n, (T(4), T(4)))
    p = ParticleSet{2,T}(16 * per_cell)
    rng = Xoshiro(1)
    for (i, (k, I)) in enumerate(Iterators.product(1:per_cell, CartesianIndices((4, 4))))
        p.x[1][i] = I[1] - 1 + (k - T(0.5)) / per_cell
        p.x[2][i] = I[2] - T(0.5)
        p.weight[i] = one(T) / per_cell
        foreach(c -> p.v[c][i] = T(0.3) * randn(rng, T), 1:3)
    end
    species = [p]
    source = OpenHallReservoir(one(T), zero(T), T(0.3); weight = one(T) / per_cell)
    st = OpenHallHybrid(
        op,
        HybridModel(IsothermalElectrons(T(0.1))),
        species,
        [(source, source)];
        rng = Xoshiro(2),
        max_levels = 8,
        max_births = 1000,
        max_particles = 1000,
        max_draws = 100_000,
        B = ntuple(c -> fill(c == 2 ? one(T) : zero(T), n), 3),
    )
    init!(st, species)
    h = T(1 / 64)
    step!(st, species, h)
    cache = st.work.electron_energy
    @test cache.valid && isequal(cache.density, st.fields.n) && !isempty(cache.terms)
    @test issubset(keys(cache.logs), keys(cache.terms))
    # The dyadic terms equal the rational density terms of every node.
    reference = Dict{UInt64,H._OpenHallQ}()
    face, interior = H._open_hall_cell_volumes(op)
    temperature = H._exact_rational(T(0.1))
    for I in CartesianIndices(st.fields.n)
        density = H._exact_rational(st.fields.n[I])
        volume = H._open_hall_end_node(I[1], op.n[1]) ? face : interior
        H._isothermal_add_density_terms!(reference, density, temperature * density * volume)
    end
    @test H._open_hall_electron_terms(st, st.fields) == reference
    # Runs of equal densities on interior nodes and faces, a value shared by both, a
    # doubled value and a power of two give the terms of every node too.
    repeated = copy(st.fields.n)
    v = repeated[2, 1]
    repeated[2:(end-1), 1:2] .= v
    repeated[1, :] .= v
    repeated[end, :] .= 2v
    repeated[end, 1] = T(0.5)
    expected = Dict{UInt64,H._OpenHallQ}()
    for I in CartesianIndices(repeated)
        density = H._exact_rational(repeated[I])
        volume = H._open_hall_end_node(I[1], op.n[1]) ? face : interior
        H._isothermal_add_density_terms!(expected, density, temperature * density * volume)
    end
    @test H._open_hall_electron_terms(st, (; n = repeated)) == expected
    fresh = H._open_hall_energy_interval(st, st.fields, species)
    @test fresh == st.last_report.energy_after
    @test open_hall_diagnostics(st).total_energy_interval == fresh
    step!(st, species, h)
    @test st.last_report.energy_before == fresh
    # Other densities take fresh terms whatever the cache holds.
    cache.density[1] = -cache.density[1]
    cache.terms = Dict{UInt64,H._OpenHallQ}()
    @test H._open_hall_opening_energy(st, st.fields, species, cache)[2] ==
          H._open_hall_energy_interval(st, st.fields, species)
end

@testset "Mixed Hall calls reject shared storage" begin
    admit(arrays...) = HybridPlasmaPIC._mixed_noalias(arrays, "test")
    a, b = zeros(3, 4), zeros(Float32, 5)
    empty = Float64[]
    @test admit(a, b, copy(a), empty, Float64[]) === nothing
    for pair in ((a, a), (a, vec(a)), (reshape(a, 4, 3), vec(a)), (empty, empty))
        @test_throws ArgumentError admit(pair[1], b, pair[2])
    end
    op = MixedShockOperators((3, 4), (1.0, 1.0))
    v = ntuple(_ -> zeros(3, 4), 3)
    @test_throws ArgumentError mixed_curl!(v, v, op)
    @test_throws ArgumentError mixed_curl!((v[1], v[2], v[2]), ntuple(_ -> zeros(3, 4), 3), op)
end

@testset "Mixed Hall operator identities" begin
    T = Float64
    for D in (2, 3)
        n = D == 2 ? (5, 4) : (4, 3, 3)
        L = ntuple(d -> T(d + 1), D)
        op = MixedShockOperators(n, L)
        rng = MersenneTwister(19)
        a = rand(rng, T, op.n)
        b = rand(rng, T, op.n)
        grad = ntuple(_ -> zeros(T, op.n), D)
        mixed_gradient!(grad, a, op)
        tol = T(2e-11)
        for d = 1:D
            dt = zeros(T, op.n)
            mixed_derivative_transpose!(dt, b, op, d)
            lhs = sum(grad[d] .* b)
            rhs = sum(a .* dt)
            @test isapprox(lhs, rhs; rtol = tol, atol = tol * max(one(T), abs(lhs), abs(rhs)))
        end
        A = ntuple(_ -> rand(rng, T, op.n), 3)
        curlA = ntuple(_ -> zeros(T, op.n), 3)
        mixed_curl!(curlA, A, op)
        divcurl = zeros(T, op.n)
        mixed_divergence!(divcurl, curlA, op)
        scale = max(one(T), maximum(abs, curlA[1]))
        @test maximum(abs, divcurl) <= tol * scale
        f = rand(rng, T, op.n)
        gf = ntuple(_ -> zeros(T, op.n), D)
        mixed_gradient!(gf, f, op)
        v = ntuple(c -> c <= D ? gf[c] : zeros(T, op.n), 3)
        curlg = ntuple(_ -> zeros(T, op.n), 3)
        mixed_curl!(curlg, v, op)
        scale2 = max(one(T), maximum(abs, gf[1]))
        @test maximum(maximum(abs, c) for c in curlg) <= tol * scale2
        B = ntuple(_ -> rand(rng, T, op.n), 3)
        E = ntuple(_ -> rand(rng, T, op.n), 3)
        J = ntuple(_ -> zeros(T, op.n), 3)
        rate = ntuple(_ -> zeros(T, op.n), 3)
        mixed_curl!(J, B, op)
        mixed_curl!(rate, E, op)
        foreach(a -> a .*= -one(T), rate)
        budget = mixed_magnetic_rate_budget(B, E, J, rate, op)
        reference =
            abs(budget.magnetic_power) + abs(budget.current_work) + abs(budget.outward_poynting)
        relative = abs(budget.identity_residual) / max(one(budget.identity_residual), reference)
        @test relative <= tol
    end
end

@testset "Mixed Hall projection solves independent rows and checks every physical row" begin
    # At k_y=k_z=1 form a feasible interior tangent wave plus a known
    # correction: volume multiplier Qx*cos(y+z), right current multiplier
    # cos(y+z), and a transverse-DC normal field. Both tangent corrections
    # are derived from the Euclidean transpose and measured in Q units.
    T = Float64
    for nx in (3, 4)
        op = MixedShockOperators((nx, 4, 4), (T(nx - 1), T(2π), T(2π)))
        target = ntuple(_ -> zeros(T, op.n), 3)
        input = map(copy, target)
        sine = T[0, 1, 0, -1]
        for I in CartesianIndices(op.n)
            x, y, z = Tuple(I)
            wave = sine[mod1(y + z - 1, 4)] / 8
            interior = 1 < x < nx
            target[2][I] = interior ? wave : zero(T)
            target[3][I] = -target[2][I]
            input[1][I] = T(1 / 16)
            input[2][I] = target[2][I] + wave - (x == nx ? 2wave : zero(T))
            input[3][I] = target[3][I] + wave + (x == nx ? 2wave : zero(T))
        end
        out = map(similar, input)
        report = project_mixed_field!(out, input, op, MixedHallProjectionWorkspace(op))
        @test report.solve.equation.passed && report.solve.constraints.passed
        @test report.work_passed && report.energy_passed
        @test all(maximum(abs, out[c] .- target[c]) <= 128eps(T) for c = 1:3)
        # The same projection of a rate cannot change its Q product with the
        # feasible field, beyond the gate on represented work.
        rate = map(similar, input)
        power = project_mixed_rate!(rate, input, target, op, MixedHallProjectionWorkspace(op))
        @test power.work_passed && all(maximum(abs, rate[c] .- target[c]) <= 128eps(T) for c = 1:3)
    end

    # A represented Float64 divergence can break a redundant SBP sum even
    # on a nearly feasible field. In the odd-y/odd-z class, the x=3 rows
    # (b - 1)/2 and (-b - 1)/2 round asymmetrically before transverse
    # cancellation. The original full equation then has no algebraic solution.
    n = (5, 4, 4)
    op = MixedShockOperators(n, (4.0, Float64(2π), Float64(2π)))
    feasible = ntuple(_ -> zeros(n), 3)
    sine = (0.0, 1.0, 0.0, -1.0)
    cosine = (1.0, 0.0, -1.0, 0.0)
    for y = 1:4, z = 1:4
        feasible[1][2, y, z] = cosine[y]
        feasible[2][1, y, z] = -sine[y]
        feasible[2][3, y, z] = sine[y] / 2
    end
    input = map(copy, feasible)
    b = 2.0^-53
    for z = 1:4
        input[1][4, 1, z] = b * cosine[z]
        input[3][3, 1, z] = -(b / 2) * sine[z]
        input[3][5, 1, z] = b * sine[z]
    end
    out = map(similar, input)
    report = project_mixed_field!(out, input, op, MixedHallProjectionWorkspace(op))
    @test report.solve.equation.passed && report.solve.constraints.passed
    @test report.work_passed && report.energy_passed
    @test !report.solve.full_equation.passed
    # In Q norm the exact projection cannot increase the distance to the
    # known feasible field. 16b also allows for stored-sample rounding.
    @test all(maximum(abs, out[c] .- feasible[c]) <= 16b for c = 1:3)
end

@testset "Mixed Hall projection on $n cells in $T" for T in (Float32, Float64),
    n in ((65, 16), (17, 6, 5), (3, 1))

    op = MixedShockOperators(n, ntuple(d -> d == 1 ? T(n[1] - 1) / 8 : T(d), length(n)))
    rng = MersenneTwister(7)
    noise() = ntuple(_ -> randn(rng, T, n), 3)
    work = MixedHallProjectionWorkspace(op)
    function project(field)
        projected = map(similar, field)
        project_mixed_field!(projected, field, op, work)
        return projected
    end
    norm = reshape(op.sbp.H ./ op.dx[1], :, ntuple(_ -> 1, length(n) - 1)...)
    product(a, b) = sum(c -> sum(norm .* Float64.(a[c]) .* b[c]), 1:3)
    input, feasible = noise(), project(noise())
    out = project(input)
    # The removed part of a field is orthogonal to every feasible field, and the
    # projection keeps feasible fields.
    removed = map(-, input, out)
    bound = 100eps(T) * sqrt(product(feasible, feasible) * product(removed, removed))
    @test abs(product(feasible, removed)) <= bound
    again = project(out)
    @test all(c -> maximum(abs, again[c] .- out[c]) <= 100eps(T), 1:3)
    rate = map(similar, input)
    @test project_mixed_rate!(rate, input, out, op, work).work_passed
    @test rate == out
    # Scaling by a power of two is exact.
    large = project(map(a -> ldexp.(a, 40), input))
    @test all(c -> large[c] == ldexp.(out[c], 40), 1:3)
end

@testset "Mixed Hall projection sums and maxima in $T" for T in (Float32, Float64)
    H, Q = HybridPlasmaPIC, Rational{BigInt}
    rng = Xoshiro(83)
    op = MixedShockOperators((5, 4), (T(1), T(2)))
    vector(scale) = ntuple(_ -> scale .* randn(rng, T, op.n), 3)
    half(I) = I[1] == 1 || I[1] == op.n[1] ? 1 // 2 : 1 // 1
    nodes = [(c, I) for c = 1:3 for I in CartesianIndices(op.n)]
    for small in (eps(T), T(0.1), T(8)), exact_subtraction in (false, true)
        old, beta, field = vector(one(T)), vector(small), vector(T(3))
        # Integers of this size subtract without rounding.
        exact_subtraction && foreach(a -> a .= round.(8 .* a), (old..., beta...))
        new = map((a, b) -> a .- b, old, beta)
        @test H._mixed_qdot(field, old, op) ==
              sum(half(I) * Q(field[c][I]) * Q(old[c][I]) for (c, I) in nodes)
        change(c, I) = Q(new[c][I]) - Q(old[c][I])
        dot, norm = H._mixed_actual_difference(field, new, old, op)
        @test dot == sum(half(I) * Q(field[c][I]) * change(c, I) for (c, I) in nodes)
        @test norm == sum(half(I) * change(c, I)^2 for (c, I) in nodes)
        defect = H._mixed_subtraction_defect(old, new, beta)
        @test defect == maximum(abs(change(c, I) + Q(beta[c][I])) for (c, I) in nodes)
        @test iszero(defect) == exact_subtraction
        source, image = vec(old[1]), vec(new[1])
        maxima = H._mixed_equation_maxima(source, row -> image[row], isodd)
        error(row) = abs(Q(source[row]) - Q(image[row]))
        odd = 1:2:length(source)
        @test maxima == (
            maximum(error, odd),
            maximum(row -> abs(Q(source[row])), odd),
            maximum(error, eachindex(source)),
            maximum(row -> abs(Q(source[row])), eachindex(source)),
        )
    end
end

@testset "Reused exact product sums keep their results" begin
    H = HybridPlasmaPIC
    rng = Xoshiro(84)
    op = MixedShockOperators((5, 4), (1.0, 2.0))
    vector() = ntuple(_ -> randn(rng, op.n), 3)
    sums = ntuple(_ -> H._ExactProductSum(), Val(5))
    for _ = 1:3
        field, candidate, input, rate = vector(), vector(), vector(), vector()
        # Dirty the sums with unrelated products first.
        foreach(sum -> H._add_product!(sum, 3.0, 5.0), sums)
        @test H._mixed_qdot(field, input, op, sums[1], sums[2]) ==
              H._mixed_qdot(field, input, op)
        @test H._mixed_actual_difference(
            field,
            candidate,
            input,
            op,
            (sums[1], sums[2]),
            (sums[3], sums[4]),
        ) == H._mixed_actual_difference(field, candidate, input, op)
        fresh = H._mixed_magnetic_budget(field, candidate, input, rate, op)
        reused = H._mixed_magnetic_budget(field, candidate, input, rate, op, sums)
        @test all(
            name -> getproperty(reused, name) == getproperty(fresh, name),
            propertynames(fresh),
        )
        scales = H._mixed_source_scales(op)
        H._add_product!(sums[1], 7.0, 9.0)
        @test H._mixed_source_scales(op, sums[1]) == scales
        pressure = abs.(randn(rng, op.n))
        @test H._open_hall_electron_internal(op, 5 / 3, pressure, sums[1]) ==
              H._open_hall_electron_internal(op, 5 / 3, pressure)
    end
end

@testset "Mixed Hall uniform upstream equilibrium" begin
    T = Float64
    for D in (2, 3)
        n = D == 2 ? (5, 4) : (4, 3, 3)
        op = MixedShockOperators(n, ntuple(d -> T(d + 1), D))
        B = (zeros(T, op.n), zeros(T, op.n), fill(T(0.7), op.n))
        density = fill(T(1.3), op.n)
        ui = (fill(T(0.4), op.n), zeros(T, op.n), zeros(T, op.n))
        physics = HybridModel(IsothermalElectrons(T(0.2)))
        work = MixedHallWorkspace(op)
        out = ntuple(_ -> zeros(T, op.n), 3)
        report = mixed_hall_rhs!(out, B, density, ui, physics, op, work)
        @test all(a -> all(iszero, a), out)
        @test all(a -> all(iszero, a), report.J)
        @test all(a -> all(isfinite, a), report.E)
        # Uniform flow has no current or pressure gradient, so the Ohm field is
        # exactly -ui x B and spatially uniform in every component.
        expected_ey = T(0.4) * T(0.7)
        @test all(iszero, report.E[1])
        @test all(==(expected_ey), report.E[2])
        @test all(iszero, report.E[3])
        @test iszero(report.budget.identity_residual)
    end
end

@testset "Mixed Hall products outside the normal range $T" for T in (Float32, Float64)
    op = MixedShockOperators((5, 4), (T(3), T(4)))
    tiny = sqrt(floatmin(T)) / 1024
    uniform(values) = map(value -> fill(value, op.n), values)
    physics = HybridModel(IsothermalElectrons(zero(T)))
    out = uniform((one(T), one(T), one(T)))
    work = MixedHallWorkspace(op)
    rate!(B, ui) = mixed_hall_rhs!(out, uniform(B), ones(T, op.n), uniform(ui), physics, op, work)
    # A field of subnormal products cannot be differentiated accurately.
    @test_throws "underflows" rate!((zero(T), zero(T), tiny), (tiny, zero(T), zero(T)))
    @test all(a -> all(isone, a), out)
    # One product underflows beside a normal one, so -u×B keeps its full accuracy.
    report = rate!((one(T), zero(T), tiny), (tiny, zero(T), T(1 / 8)))
    @test all(==(-T(1 / 8)), report.E[2])
    @test all(a -> all(iszero, a), out)
end

@testset "Open Hall interior flights and kick sums in $T" for T in (Float32, Float64)
    H, Q = HybridPlasmaPIC, Rational{BigInt}
    rng = Xoshiro(59)
    lengths, h = (T(0.7), T(3), T(1.1)), T(0.05)
    quick = 0
    for k = 1:400
        position = ntuple(d -> lengths[d] * rand(rng, T), 3)
        k % 5 == 0 && (position = Base.setindex(position, rand(rng, (zero(T), lengths[1])), 1))
        velocity = ntuple(_ -> T(4) * randn(rng, T), 3)
        # Aim some flights exactly at a wall.
        k % 7 == 0 && (velocity = Base.setindex(velocity, (lengths[1] - position[1]) / h, 1))
        endpoint = H._open_hall_interior_flight(position, velocity, h, lengths)
        endpoint === nothing && continue
        quick += 1
        @test H._open_hall_ballistic(position, velocity, Q(h), lengths) ==
              (face = 0, position = endpoint)
    end
    @test quick > 200
    ps = ParticleSet{3,T}(0; q = T(-0.7), m = T(1.3))
    sums = H._OpenHallKickSums()
    energy = work = zero(Q)
    momentum = zeros(Q, 3)
    for _ = 1:50
        weight = rand(rng, T)
        before, after, electric = ntuple(_ -> ntuple(_ -> randn(rng, T), 3), 3)
        H._open_hall_note_kick!(sums, weight, before, after, electric)
        a, b, e = map(x -> collect(Q.(x)), (after, before, electric))
        energy += Q(ps.m) * Q(weight) * sum(a .^ 2 .- b .^ 2) / 2
        work += Q(h) * Q(ps.q) * Q(weight) * sum((a .+ b) .* e) / 2
        momentum .+= Q(ps.m) * Q(weight) .* (a .- b)
    end
    @test H._open_hall_kick_totals(sums, ps, Q(h)) == (energy, work, Tuple(momentum))
end

@testset "Open Hall pressure flux, rate and sums in $T" for T in (Float32, Float64)
    H, Q = HybridPlasmaPIC, Rational{BigInt}
    rng, gamma = Xoshiro(61), T(5 / 3)
    H_weights, area = T[0.5, 1, 0.5], Q(3 // 7)
    sums = H._OpenHallPressureSums()
    work = power = zero(Q)
    settled = 0
    certified_rate(args...) =
        H._open_hall_round_rate(T, H._open_hall_advective_rate(Float64(gamma), args...))
    for k = 1:600
        # Every third row spans the number range, and the next one nearly cancels.
        spread = k % 3 == 0 ? exponent(floatmax(T)) ÷ 4 : 2
        draw() = ldexp(randn(rng, T), rand(rng, (-spread):spread))
        ions, currents, gradients = ntuple(_ -> ntuple(_ -> draw(), 3), 3)
        reciprocal, pressure, divergence = abs(draw()), abs(draw()), draw()
        k % 3 == 1 && (ions = map(J -> J * reciprocal, currents))
        velocity = collect(Q.(ions) .- Q.(currents) .* Q(reciprocal))
        flux = H._open_hall_pressure_flux(pressure, ions[1], currents[1], reciprocal)
        @test flux === H._from_exact(T, Q(pressure) * velocity[1])
        row_work = sum(velocity .* Q.(gradients))
        exact = H._from_exact(T, -Q(gamma) * Q(divergence) + (Q(gamma) - 1) * row_work)
        row = (ions, currents, reciprocal, gradients)
        rate, certified = certified_rate(divergence, row...)
        certified && @test rate === exact
        settled += certified
        isfinite(exact) || continue
        face = isodd(k)
        H._open_hall_add_pressure!(sums, face, row..., exact)
        volume = area * (face ? 1 // 2 : 1)
        work += volume * row_work
        power += volume * Q(exact) / (Q(gamma) - 1)
    end
    @test settled > 300
    @test H._open_hall_pressure_totals(sums, area, Q(gamma) - 1, H_weights) == (work, power)
    # A plasma at rest has a certain zero rate, and unresolved values are refused.
    rest, one3 = ntuple(_ -> zero(T), 3), ntuple(_ -> one(T), 3)
    @test certified_rate(zero(T), rest, rest, one(T), one3) === (zero(T), true)
    @test !last(certified_rate(T(NaN), one3, rest, one(T), one3))
    @test !last(certified_rate(zero(T), one3, one3, one(T), one3))
end

_open_hall_outward(side, velocity) = side == 1 ? -velocity : velocity

# The rate of one cell from the rational sum of advection, upwind face flux, conduction
# and relaxation must match both evaluation paths to the last bit.
@testset "Open Hall pressure rate of one cell in $T" for T in (Float32, Float64)
    H, Q = HybridPlasmaPIC, Rational{BigInt}
    rng, gamma = Xoshiro(67), T(5 / 3)
    op = MixedShockOperators((5, 4, 4), (T(1), T(2), T(3)))
    inflow = (T(5 / 4), T(7 / 8))
    constants = H._open_hall_rate_constants(op, gamma, inflow)
    area, weights = Q(op.dx[2]) * Q(op.dx[3]), Q.((op.sbp.H[1], op.sbp.H[2]))
    settled, entered = 0, 0
    for k = 1:600
        side = k % 3
        region = side == 0 ? 2 : 1
        # Some cells rest, and some relax at a temperature that is almost reached.
        draw() = k % 7 == 0 ? zero(T) : randn(rng, T)
        ions, currents, gradients = ntuple(_ -> ntuple(_ -> draw(), 3), 3)
        pressure, density = 1 + rand(rng, T), 1 + rand(rng, T)
        reciprocal, divergence = inv(density), draw()
        velocity = Q.(ions) .- Q.(currents) .* Q(reciprocal)
        flux = H._from_exact(T, Q(pressure) * velocity[1])
        frequency = k % 5 == 0 ? zero(T) : rand(rng, T)
        temperature = k % 4 == 0 ? pressure / density : 1 + rand(rng, T)
        pair(x) = (x, x * eps() / 4)
        transfers = ntuple(_ -> (pair(randn(rng)), pair(randn(rng))), 3)
        cell = (;
            index = CartesianIndex(1, 1, 1),
            side,
            region,
            row = (ions, currents, reciprocal, gradients),
            divergence,
            flux,
            pressure,
            density,
        )
        thermostat = (rate = frequency, temperature = temperature)
        volume = area * weights[region]
        rate = -Q(gamma) * Q(divergence) + (Q(gamma) - 1) * sum(velocity .* Q.(gradients))
        if side != 0
            outward = _open_hall_outward(side, velocity[1])
            trace = outward < 0 ? inflow[side] : pressure
            stored = (side == 1 ? -1 : 1) * Q(flux)
            rate += Q(gamma) * (stored - outward * Q(trace)) / weights[1]
            entered += outward < 0
        end
        advective = H._from_exact(T, rate)
        power = sum(sum(x -> Q(x[1]) + Q(x[2]), pairs) for pairs in transfers)
        rate += (Q(gamma) - 1) * power / volume
        conducted = H._from_exact(T, rate)
        source = Q(frequency) * (Q(temperature) * Q(density) - Q(pressure))
        relaxed = H._from_exact(T, rate + source)
        expected = (;
            advective,
            conducted,
            heated = conducted,
            relaxed,
            entering = side != 0 && _open_hall_outward(side, velocity[1]) < 0,
            direction = Int(sign(source)),
        )
        exact, inward, _ =
            H._open_hall_exact_cell(T, constants, cell, transfers, nothing, thermostat)
        @test exact === expected && iszero(inward)
        fast, certain = H._open_hall_certified_cell(T, constants, cell, transfers, thermostat)
        certain && @test fast === expected
        settled += certain
    end
    @test settled > 570 && entered > 100
end

@testset "Open Hall boundary rows round their exact value once in $T" for T in (Float32, Float64)
    H, Q = HybridPlasmaPIC, Rational{BigInt}
    rng = Xoshiro(61)
    settled = 0
    for k = 1:600
        # The second half covers the whole exponent range, which needs rational rows.
        range = k <= 300 ? (-8:8) : (exponent(floatmin(T)):exponent(floatmax(T))-1)
        draw() = ldexp(1 + rand(rng, T), rand(rng, range)) * rand(rng, (-1, 1))
        B, speed, spacing = draw(), k % 7 == 0 ? zero(T) : abs(draw()), abs(draw())
        target = k % 5 == 0 ? B : k % 5 == 1 ? nextfloat(B) : draw()
        exact = H._from_exact(T, -Q(speed) * (Q(B) - Q(target)) / Q(spacing))
        @test H._open_hall_sat_row(B, target, speed, spacing) === exact
        settled += last(H._open_hall_sat_certified(B, target, speed, spacing))
        raw = k % 5 == 2 ? -B : draw()
        @test H._open_hall_sat_assemble(raw, B) === H._from_exact(T, Q(raw) + Q(B))
    end
    @test settled >= 300
    signs = ((-zero(T), -zero(T)), (-zero(T), zero(T)), (one(T), -one(T)))
    @test all(pair -> H._open_hall_sat_assemble(pair...) === zero(T), signs)
end

@testset "Open Hall SAT perturbation control" begin
    T = Float64
    for D in (2, 3)
        n = D == 2 ? (5, 4) : (4, 3, 3)
        op = MixedShockOperators(n, ntuple(d -> T(d + 1), D))
        p = ParticleSet{D,T}(prod(op.n))
        for (i, I) in enumerate(CartesianIndices(op.n))
            for d = 1:D
                p.x[d][i] = op.coordinates[d][I[d]]
            end
            p.weight[i] = op.sbp.H[I[1]] * prod(op.dx[2:end])
        end
        left = OpenHallReservoir(T(8), one(T), zero(T))
        right = OpenHallReservoir(zero(T), zero(T), zero(T))
        targets = ((zero(T), zero(T)), (zero(T), zero(T)))
        Bseed = ntuple(_ -> zeros(T, op.n), 3)
        width = op.L[1] / T(4)
        for I in CartesianIndices(op.n)
            Bseed[3][I] = T(0.1) * exp(-op.coordinates[1][I[1]] / width)
        end
        st = OpenHallHybrid(
            op,
            HybridModel(IsothermalElectrons(zero(T))),
            [p],
            [(left, right)];
            rng = Xoshiro(41),
            max_levels = 4,
            max_births = 32,
            max_particles = 256,
            max_draws = 1024,
            targets = targets,
            sat_speeds = (T(0.5), T(0.5)),
            B = Bseed,
        )
        init!(st, [p])
        before = copy(st.fields.B[3])
        step!(st, [p], T(1 / 8))
        @test st.last_report.field.sat_work < 0
        @test st.last_report.births > 0
        @test maximum(abs, st.fields.B[3]) < maximum(abs, before)
        @test all(isfinite, st.fields.n)
    end
end

# The cubic spline in closed form on unit cells. Nodes beyond a wall fold onto it,
# and wall nodes own half cells.
# Very heavy ions at unit density drift along x, so each tangential field component obeys
# a linear equation that a dense derivative matrix solves without the model's factorization.
function _axial_open_hall(de2, eta, speed, By, Bz)
    nodes = length(By)
    ions = ParticleSet{2,Float64}(2 * (nodes - 1); m = 1e12)
    for p in eachindex(ions.weight)
        ions.x[1][p], ions.x[2][p] = (p - 1 / 2) / 4, 1 / 2
        ions.v[1][p], ions.weight[p] = speed, 1 / 4
    end
    closed = OpenHallReservoir(0.0, 0.0, 0.0)
    stepper = OpenHallHybrid(
        MixedShockOperators((nodes, 1), ((nodes - 1) / 2, 1.0)),
        HybridModel(IsothermalElectrons(0.0); de2, η = eta),
        [ions],
        [(closed, closed)];
        rng = Xoshiro(61),
        max_levels = 4,
        max_births = 1,
        max_particles = 64,
        max_draws = 64,
        sat_speeds = (0.0, 0.0),
        B = (zeros(nodes, 1), reshape(By, nodes, 1), reshape(Bz, nodes, 1)),
    )
    init!(stepper, [ions])
    return stepper, ions
end

@testset "Axial open Hall induction $name" for (name, de2, eta) in (
    ("with inertia", 0.3, 0.0),
    ("with resistivity", 0.0, 0.05),
    ("with both", 0.3, 0.05),
)
    nodes, speed, dt = 9, 0.2, 1 / 32
    x = [(i - 1) / 2 for i = 1:nodes]
    By, Bz = (@. 1 / 2 + exp(-(x - 2)^2) / 4), (@. 1 / 8 - sin(x) / 16)
    D = zeros(nodes, nodes)
    for i = 1:nodes
        lo, hi = max(1, i - 1), min(nodes, i + 1)
        D[i, lo], D[i, hi] = -2 / (hi - lo), 2 / (hi - lo)
    end
    interior = Diagonal([1 < i < nodes for i = 1:nodes])
    # Ey = electric*Bz and Ez = -electric*By with the ideal values on both faces.
    electric = (I - de2 * interior * D^2) \ (speed * I - eta * interior * D)
    evolve(B, time) = exp(-time * D * electric) * B

    st, ions = _axial_open_hall(de2, eta, speed, By, Bz)
    snapshot() = deepcopy((
        (ions.x, ions.v, ions.weight),
        HybridPlasmaPIC._hybrid_field_state(st.fields),
        (st.time[], st.step[]),
    ))
    foreach(_ -> step!(st, [ions], dt), 1:4)
    @test maximum(abs, vec(st.fields.B[2]) - evolve(By, 4dt)) <= 1e-12
    @test maximum(abs, vec(st.fields.B[3]) - evolve(Bz, 4dt)) <= 1e-12
    @test all(iszero, st.fields.B[1])
    @test maximum(abs, vec(st.fields.E[2]) - electric * vec(st.fields.B[3])) <= 1e-12
    @test maximum(abs, vec(st.fields.E[3]) + electric * vec(st.fields.B[2])) <= 1e-12

    # The kick leaves out the direct resistive force, so heavy ions keep their speed.
    @test all(v -> abs(v - speed) <= 1e-11, ions.v[1])
    report = open_hall_diagnostics(st)
    volume = [(1 < i < nodes ? 1 : 1 / 2) / 2 for i = 1:nodes]
    current = (D * vec(st.fields.B[2]), D * vec(st.fields.B[3]))
    if de2 > 0
        energy = de2 / 2 * sum(J -> sum(volume .* J .^ 2), current)
        @test report.electron_inertia.current_energy ≈ energy rtol = 1e-12
    end
    if eta > 0
        # Simpson's rule over the smooth exact solution gives the heat of all four steps.
        function heating(time)
            fields = (evolve(By, time), evolve(Bz, time))
            return eta * sum(B -> sum(volume .* (interior * (D * B)) .^ 2), fields)
        end
        times = range(0, 4dt; length = 65)
        weights = [k in (1, 65) ? 1 : iseven(k) ? 4 : 2 for k = 1:65]
        heat = sum(weights .* heating.(times)) * step(times) / 3
        @test report.ohmic.cumulative_joule_heat_outward ≈ heat rtol = 1e-10
    end

    mktempdir() do directory
        checkpoint, archive = joinpath(directory, "axial.chk"), joinpath(directory, "axial.run")
        save_checkpoint(checkpoint, st, [ions])
        archive_run(archive, st, [ions]; rng_seed = 61)
        saved = snapshot()
        step!(st, [ions], dt)
        expected = snapshot()
        for (load!, path) in ((load_checkpoint!, checkpoint), (load_archive!, archive))
            load!(st, [ions], path)
            @test isequal(snapshot(), saved)
            step!(st, [ions], dt)
            @test isequal(snapshot(), expected)
        end
        other, others = _axial_open_hall(de2 + 0.1, eta, speed, By, Bz)
        @test_throws ArgumentError load_checkpoint!(other, [others], checkpoint)
    end
    # A field of subnormal products cannot be completed or differentiated accurately.
    tiny = sqrt(floatmin(Float64)) / 1024
    @test_throws "underflows" _axial_open_hall(de2, eta, tiny, zeros(nodes), fill(tiny, nodes))
end

@testset "Cubic open Hall deposit, gather and restart" begin
    Q = Rational{BigInt}
    spline(r) = r < 1 ? (4 - 6r^2 + 3r^3) / 6 : r < 2 ? (2 - r)^3 / 6 : zero(r)
    n = (5, 4)
    op = MixedShockOperators(n, (4.0, 4.0))
    function weight(x, y, I)
        near = filter(i -> clamp(i, 0, 4) == I[1] - 1, -2:6)
        along = sum(i -> spline(abs(Q(x) - i)), near)
        return along * sum(j -> spline(abs(Q(y) - j)), (I[2] - 1) .+ (-4, 0, 4))
    end
    function build(shape)
        loaded = ParticleSet{2,Float64}(40)
        for p = 1:40
            i, j = (p - 1) % 5, ((p - 1) ÷ 5) % 4
            loaded.x[1][p] = clamp(i + (mod(3p, 8) - 4) / 16, 0, 4)
            loaded.x[2][p] = mod(j + (mod(5p, 8) - 4) / 8, 4)
            foreach(c -> loaded.v[c][p] = (mod(c * p, 7) - 3) / 16, 1:3)
            loaded.weight[p] = (1 + mod(p, 3)) / 4
        end
        closed = OpenHallReservoir(0.0, 0.0, 0.0)
        magnetic = [c == 3 ? exp(-x) / 8 : 0.0 for x = 0:4, _ = 1:4, c = 1:3]
        stepper = OpenHallHybrid(
            op,
            HybridModel(IsothermalElectrons(0.0)),
            [loaded],
            [(closed, closed)];
            rng = Xoshiro(43),
            max_levels = 4,
            max_births = 1,
            max_particles = 64,
            max_draws = 64,
            targets = ((0.0, 0.0), (0.0, 0.0)),
            sat_speeds = (0.5, 0.5),
            B = ntuple(c -> magnetic[:, :, c], 3),
            shape,
        )
        return stepper, loaded
    end
    st, ps = build(PCS())
    init!(st, [ps])
    markers() = eachindex(ps.weight)
    function check_moments()
        for I in CartesianIndices(n)
            shares = [Q(ps.weight[p]) * weight(ps.x[1][p], ps.x[2][p], I) for p in markers()]
            volume = I[1] in (1, 5) ? 1 // 2 : 1 // 1
            @test abs(st.fields.n[I] - sum(shares) / volume) <= 32eps() * sum(shares) / volume
            for c = 1:3
                mean = sum(shares .* Q.(ps.v[c])) / sum(shares)
                @test abs(st.fields.ui[c][I] - mean) <= 64eps()
            end
        end
    end
    check_moments()
    step!(st, [ps], 1 / 8)
    @test 0 < st.last_report.exits && length(ps.weight) == 40 - st.last_report.exits
    check_moments()

    rng = Xoshiro(47)
    fields = (E = ntuple(_ -> randn(rng, n), 3), B = ntuple(_ -> randn(rng, n), 3))
    HybridPlasmaPIC._open_hall_gather!(st, ps, fields)
    for (out, field) in ((st.work.Ep, fields.E), (st.work.Bp, fields.B)), c = 1:3, p in markers()
        share(I) = weight(ps.x[1][p], ps.x[2][p], I) * Q(field[c][I])
        @test abs(out[c][p] - sum(share, CartesianIndices(n))) <= 64eps()
    end

    snapshot(st, ps) = deepcopy((
        (ps.x, ps.v, ps.weight, ps.id, ps.tag),
        HybridPlasmaPIC._hybrid_field_state(st.fields),
        (st.time[], st.step[], st.last_dt[]),
    ))
    mktempdir() do directory
        checkpoint, archive = joinpath(directory, "cubic.chk"), joinpath(directory, "cubic.run")
        save_checkpoint(checkpoint, st, [ps])
        archive_run(archive, st, [ps]; rng_seed = 43)
        saved = snapshot(st, ps)
        step!(st, [ps], 1 / 16)
        expected = snapshot(st, ps)
        for (load!, path) in ((load_checkpoint!, checkpoint), (load_archive!, archive))
            load!(st, [ps], path)
            @test isequal(snapshot(st, ps), saved)
            step!(st, [ps], 1 / 16)
            @test isequal(snapshot(st, ps), expected)
        end
        linear, others = build(CIC())
        @test_throws ArgumentError load_checkpoint!(linear, [others], checkpoint)
    end
end

# The donor scheme written out once more in rationals on unit cells. End nodes
# own half cells, and γ - 1 = 1/2.
@testset "Donor pressure map against a separate transcription" begin
    op = MixedShockOperators((4, 3), (3.0, 3.0))
    volume = [i in (1, 4) ? 1 // 2 : 1 // 1 for i = 1:4, _ = 1:3]
    velocity = ntuple(d -> [cospi((i + d * j) / 5) / 2 for i = 1:4, j = 1:3], 3)
    pressure = [i == j == 2 ? 0.0 : 1 + sinpi((2i + j) / 7) / 3 for i = 1:4, j = 1:3]
    inlet = (0.75, 1.25)
    Q = Rational{BigInt}
    vx, vy = map(a -> Q.(a), velocity)
    function rate(energy)
        e = energy ./ volume
        return map(CartesianIndices(e)) do I
            i, j = Tuple(I)
            up, down = mod1(j + 1, 3), mod1(j - 1, 3)
            # Volume leaving through each side, and the energy density beyond it.
            sides = (
                i == 4 ? (vx[i, j], 2 * Q(inlet[2])) : ((vx[i, j] + vx[i+1, j]) / 2, e[i+1, j]),
                i == 1 ? (-vx[i, j], 2 * Q(inlet[1])) : (-(vx[i, j] + vx[i-1, j]) / 2, e[i-1, j]),
                (volume[i, j] * (vy[i, j] + vy[i, up]) / 2, e[i, up]),
                (-volume[i, j] * (vy[i, j] + vy[i, down]) / 2, e[i, down]),
            )
            carried = sum(((flow, beyond),) -> flow * (flow > 0 ? e[i, j] : beyond), sides)
            -carried - e[i, j] * sum(first, sides) / 2
        end
    end
    h = 1 / 16
    euler(u) = u .+ Q(h) / 2 .* rate(u)
    start = 2 .* Q.(pressure) .* volume
    final = euler((2 .* start .+ euler(euler(euler(start)))) ./ 3)
    options = (adiabatic_index = 1.5, electron_inflow_pressure = inlet)
    result = open_hall_pressure_transport(op, pressure, velocity, h; options...)
    @test all(abs.(result.pressure .- Float64.(final ./ (2 .* volume))) .<= eps())
    @test result.energy_before == sum(start)
    @test result.energy_after == sum(2 .* Q.(result.pressure) .* volume)
    still = open_hall_pressure_transport(op, pressure, velocity, 0; options...)
    @test still.pressure == pressure && still.pressure !== pressure
    # A uniform stream with matching inlets carries no pressure change.
    stream = ntuple(d -> fill(d / 4, 4, 3), 3)
    uniform = open_hall_pressure_transport(
        op,
        fill(0.75, 4, 3),
        stream,
        h;
        adiabatic_index = 1.5,
        electron_inflow_pressure = (0.75, 0.75),
    )
    @test all(==(0.75), uniform.pressure) && iszero(uniform.gradient_work)
    @test_throws ArgumentError open_hall_pressure_transport(op, pressure, velocity, 8; options...)
end

# Double-double stages and limb sums of the mixed donor against the rational transport step.
@testset "Open Hall donor stage equals its exact law $T $n" for T in (Float32, Float64),
    n in ((5, 4), (4, 3, 2))

    H, D = HybridPlasmaPIC, length(n)
    Q = H._exact_rational
    rng = Xoshiro(0xd0)
    op = MixedShockOperators(n, ntuple(d -> T(0.3) * n[d], D))
    graph = H._open_hall_pressure_graph(op)
    gamma, inflow = T(5) / 3, (T(0.4), zero(T))
    excess = Q(gamma) - 1
    entering = map(p -> Q(p) / excess, inflow)
    half = Q(T(1) / 48) / 2
    factors = H._open_hall_donor_factors(op, half)
    once(value) = H._from_exact(T, value)
    fast = 0
    for trial = 1:6
        sparse(amplitude) =
            [rand(rng) < 0.2 ? zero(T) : T(amplitude * randn(rng)) for _ in graph.volume]
        # Cold cells, and a last trial whose operands leave the range of the bounds.
        scale = trial == 6 ? 4Float64(floatmin(T)) : 1.0
        pressure = [rand(rng) < 0.2 ? zero(T) : T(scale * rand(rng)) for _ in graph.volume]
        start = [T(scale * rand(rng)) for _ in graph.volume]
        ui = ntuple(_ -> sparse(0.3), 3)
        hall = (
            J = ntuple(_ -> sparse(0.2), 3),
            ninv = [T(0.5 + rand(rng)) for _ in graph.volume],
            gradp = ntuple(_ -> similar(pressure), D),
        )
        exact_gradient = ntuple(_ -> zeros(Rational{BigInt}, n), D)
        for (i, j, d, area) in graph.faces, k in (i, j)
            exact_gradient[d][k] += area * (Q(pressure[j]) - Q(pressure[i])) / 2graph.volume[k]
        end
        for d = 1:D
            H._mixed_donor_gradient!(hall.gradp[d], pressure, op, d)
            @test hall.gradp[d] == once.(exact_gradient[d])
        end
        velocity(d, i) = H._open_hall_electron_velocity(ui, hall, d, i)
        geometry = H._open_hall_pressure_transport_geometry(graph, velocity)
        energy = map((p, volume) -> Q(p) * volume / excess, pressure, graph.volume)
        none = nothing
        exact = H._open_hall_pressure_transport_euler(
            energy,
            geometry,
            excess,
            entering,
            half,
            none,
            none,
            none,
            none,
            T,
            none,
            1,
        )
        stage = excess .* exact.energy ./ graph.volume
        # Heat in pressure units, as conduction and baths supply it.
        heat = (gain = Q.(pressure) ./ 7, loss = fill(Q(T(1) / 8), n))
        out = similar(pressure)
        for (warmth, gained) in ((none, 0), (heat, heat.gain)), opening in (none, start)
            H._open_hall_donor_cells!(
                out,
                pressure,
                ui,
                hall,
                inflow,
                gamma,
                factors,
                warmth,
                opening,
            )
            ideal = stage .+ gained
            @test out == once.(opening === none ? ideal : (2 .* Q.(opening) .+ ideal) ./ 3)
        end
        for I in CartesianIndices(pressure)
            value, magnitude, _ =
                H._open_hall_donor_cell(pressure, ui, hall, inflow, Float64(gamma), factors, I)
            fast += last(H._open_hall_donor_round(T, value, magnitude, none))
        end
        sums = H._open_hall_donor_sums(pressure, ui, hall, inflow)
        work, enthalpy = H._open_hall_donor_leg_work(sums, graph, factors, gamma)
        @test work.electron == exact.gradient_work
        @test work.inlet == exact.inlet_work && enthalpy == exact.outward_enthalpy
        drift(d, i) = Q(hall.J[d][i]) * Q(hall.ninv[i])
        integrate(f) = half * sum(graph.volume[i] * f(d, i) for d = 1:D, i in eachindex(pressure))
        @test work.magnetic == integrate((d, i) -> drift(d, i) * exact_gradient[d][i])
        @test work.ion == -integrate((d, i) -> Q(ui[d][i]) * exact_gradient[d][i])
        @test work.gradient_rounding == integrate() do d, i
            velocity(d, i) * (exact_gradient[d][i] - Q(hall.gradp[d][i]))
        end
        drained = H._open_hall_donor_factors(op, Q(T(100)))
        @test_throws H._OpenHallRetry H._open_hall_donor_cells!(
            out,
            pressure,
            ui,
            hall,
            inflow,
            gamma,
            drained,
            none,
            none,
        )
    end
    # The five trials in range settle without rationals.
    @test fast >= 5 * prod(n) - 2
    for trial = 1:200
        initial, stage, rate = T(rand(rng)), T(randn(rng)), T(randn(rng))
        @test H._open_hall_blend_value(initial, stage, half, Float64(half), rate) ==
              once((2 * Q(initial) + Q(stage) + half * Q(rate)) / 3)
    end
end
