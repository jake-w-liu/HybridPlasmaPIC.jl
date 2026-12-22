# Donor transport of the electron pressure between the dual cells, with heat and a bath.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = H._exact_rational
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# Both faces between the two layers of the third axis are physical.
grid(T) = MixedShockOperators((4, 3, 2), (T(1), T(2), T(3)))
width(op, I, d) = Q(d == 1 ? op.sbp.H[I[1]] : op.dx[d])
volume(op, I) = prod(d -> width(op, I, d), eachindex(op.n))
energy(op, p, γ) = sum(I -> volume(op, I) * Q(p[I]), CartesianIndices(p)) / (γ - 1)

# The next cell along an axis, or nothing behind an x face.
function neighbor(op, I, axis, direction)
    j = I[axis] + direction
    axis == 1 && !(1 <= j <= op.n[1]) && return nothing
    return Base.setindex(I, mod1(j, op.n[axis]), axis)
end

# One Euler leg of length h. A face between two cells carries the volume flow of the mean of
# their velocities, with the pressure of the cell that it leaves. An x face of the box has the
# velocity of its cell and lets the inlet pressure in. With the outward flow F of each face,
# the pressure p of a cell changes by -h/V*sum(F*p(donor) + (γ - 1)*F*p).
#
# The receipts are the work F*(p(next) - p) against the gradient inside the box, the work
# F*(p(inlet) - p) at both x faces, and the enthalpy γ/(γ - 1)*F*p(donor) that leaves there.
function donor_leg(op, p, u, inflow, γ, h)
    new, work, inlet, enthalpy = copy(p), Q(0), [Q(0), Q(0)], [Q(0), Q(0)]
    for I in CartesianIndices(p), d in eachindex(op.n), side in (-1, 1)
        J, face = neighbor(op, I, d, side), side < 0 ? 1 : 2
        next = J === nothing ? Q(inflow[face]) : p[J]
        outflow = h * side * (u[d][I] + u[d][something(J, I)]) / 2 / width(op, I, d)
        donor = outflow > 0 ? p[I] : next
        new[I] -= outflow * (donor + (γ - 1) * p[I])
        amount = volume(op, I) * outflow
        if J === nothing
            inlet[face] += amount * (donor - p[I])
            enthalpy[face] += γ / (γ - 1) * amount * donor
        else
            # Both cells of a face find the same work.
            work += amount * (next - p[I]) / 2
        end
    end
    return new, [work, inlet..., enthalpy...]
end

@testset "A donor step takes four exact legs and rounds the pressure once" begin
    for T in (Float32, Float64)
        op, rng, γ = grid(T), Xoshiro(3), Q(T(5 / 3))
        p, u = rand(rng, T, op.n), ntuple(_ -> randn(rng, T, op.n), 3)
        p[1:5:end] .= 0
        flow, inflow = map(a -> Q.(a), u), (0, 1 / 2)
        function advance(h)
            options = (adiabatic_index = 5 / 3, electron_inflow_pressure = inflow)
            return open_hall_pressure_transport(op, p, u, h; options...)
        end
        result = advance(1 / 64)
        ledger = result.ledger
        # Each leg takes half of the step. The last one starts from (2*p(0) + p(3))/3, so it
        # counts fully and the first three count by one third.
        leg(p) = donor_leg(op, p, flow, inflow, γ, Q(1 // 128))
        p1, a = leg(Q.(p))
        p2, b = leg(p1)
        p3, c = leg(p2)
        closing, d = leg((2 .* Q.(p) .+ p3) ./ 3)
        receipts = (a .+ b .+ c) ./ 3 .+ d
        @test result.pressure == H._from_exact.(T, closing)
        before, after = energy(op, p, γ), energy(op, result.pressure, γ)
        @test result.dt === T(1 / 64)
        @test (result.energy_before, result.energy_after) == (before, after)
        @test [result.gradient_work, result.inlet_pressure_work...] == receipts[1:3]
        @test ledger.delta_energy == after - before
        @test ledger.pressure_work == sum(receipts[1:3])
        @test collect(ledger.outward_enthalpy) == receipts[4:5]
        @test ledger.spatial_defect == 0
        @test ledger.rk_defect == after - energy(op, closing, γ)
        still = advance(0)
        @test still.pressure == p && still.pressure !== p && still.energy_after == before
        @test still.gradient_work == 0 && still.inlet_pressure_work == (0, 0)
    end
end

@testset "A leg of the coupled model rounds each cell once and balances its work" begin
    for T in (Float32, Float64), scale in (1.0, 4.0 * floatmin(T))
        op, rng, γ, inflow = grid(T), Xoshiro(9), T(5 / 3), (T(2 / 5), T(0))
        sparse(size) = T.(size .* randn(rng, op.n...) .* (rand(rng, op.n...) .> 1 / 5))
        vector(size) = ntuple(_ -> sparse(size), 3)
        pressure, opening, ui = abs.(sparse(scale)), abs.(sparse(scale)), vector(1 / 3)
        hall = (J = vector(1 / 4), ninv = T(1 / 2) .+ rand(rng, T, op.n), gradp = vector(scale))
        ions, drift = map(a -> Q.(a), ui), map(a -> Q.(a) .* Q.(hall.ninv), hall.J)
        electrons = map(.-, ions, drift)
        h = Q(1 // 96)
        law(u) = donor_leg(op, Q.(pressure), u, inflow, Q(γ), h)
        (moved, receipts), factors = law(electrons), H._open_hall_donor_factors(op, h)
        heat = (gain = Q.(pressure) ./ 7, loss = fill(Q(1 // 8), op.n))
        out, stage = similar(pressure), (pressure, ui, hall, inflow)
        for (warmth, start) in ((nothing, nothing), (heat, nothing), (nothing, opening))
            H._open_hall_donor_cells!(out, stage..., γ, factors, warmth, start)
            new = warmth === nothing ? moved : moved .+ heat.gain
            # The third leg of a step is averaged with two parts of its opening pressure.
            start === nothing || (new = (2 .* Q.(start) .+ new) ./ 3)
            @test out == H._from_exact.(T, new)
        end
        # The error bounds decide all ordinary cells, so no rational number is needed.
        kernel, options = H._open_hall_donor_cells!, (γ, factors, nothing, opening)
        scale == 1 && @test allocations(kernel, out, stage..., options...) == 0
        sums, graph = H._open_hall_donor_sums(stage...), H._open_hall_pressure_graph(op)
        work, enthalpy = H._open_hall_donor_leg_work(sums, graph, factors, γ)
        @test [work.electron, work.inlet..., enthalpy...] == receipts
        # The ions and the current J = n*(ui - ue) share the work of the electrons.
        gradient_work(u) = first(last(law(u)))
        @test work.ion == -gradient_work(ions) && work.magnetic == gradient_work(drift)
        stored = sum(CartesianIndices(pressure)) do I
            h * volume(op, I) * sum(d -> electrons[d][I] * Q(hall.gradp[d][I]), 1:3)
        end
        @test work.gradient_rounding == work.electron - stored
        # The magnetic field takes the average with two parts of the opening field, too.
        for size in (one(T), 4 * floatmin(T)), _ = 1:20
            a, b, rate = T.(size .* randn(rng, 3))
            mean = H._from_exact(T, (2 * Q(a) + Q(b) + Q(rate) / 64) / 3)
            @test H._open_hall_blend_value(a, b, Q(1 // 64), 1 / 64, rate) === mean
        end
    end
end

@testset "A step is accepted up to the duration that drains a cell completely" begin
    # Electrons leave through both x faces of three cells with the widths 3/8, 3/4 and 3/8.
    # A leg of length h takes the part h*(1 + (γ - 1)*(1 - 1/2))/(3/8) = 4h of the first cell.
    column(values...) = reshape(collect(Float64, values), 3, 1)
    op = MixedShockOperators((3, 1), (1.5, 1.0))
    outward, hot = (column(-1, 0, 1), column(0, 0, 0), column(0, 0, 0)), column(1, 0, 0)
    function advance(p, h; u = outward, γ = 2, inflow = (0, 0), op = op)
        options = (adiabatic_index = γ, electron_inflow_pressure = inflow)
        return open_hall_pressure_transport(op, p, u, h; options...)
    end
    @test iszero(advance(hot, 1 / 2).pressure)
    inward, large = (inflow = (1, 1), u = map(-, outward)), column(1, 1, 1) .* floatmax()
    # In single precision a small number can vanish.
    cold = zeros(Float32, 3, 1)
    single = (op = MixedShockOperators((3, 1), (1.5f0, 1.0f0)), u = (cold, copy(cold), copy(cold)))
    check_inputs(
        "step rejected: donor_transport_bound" => () -> advance(hot, nextfloat(1 / 2)),
        "step rejected: donor_pressure_range" => () -> advance(large, 1 / 4; inward...),
        "pressure must be nonnegative" => () -> advance(-hot, 1),
        "three grid-precision velocity arrays" => () -> advance(hot, 1; u = outward[1:2]),
        "adiabatic index above one" => () -> advance(hot, 1; γ = 1),
        "must survive grid conversion" => () -> advance(cold, 1; single..., γ = 1 + 1e-9),
        "two inlet pressures" => () -> advance(hot, 1; inflow = (1,)),
        "must be finite and nonnegative" => () -> advance(hot, 1; inflow = (1, -1)),
        "must be finite and nonnegative" => () -> advance(hot, 1; inflow = (Inf, 1)),
        "inlet pressure disappears" => () -> advance(cold, 1; single..., inflow = (1e-60, 0)),
        "duration disappears" => () -> advance(cold, 1e-60; single...),
    )
end

@testset "Four legs of a step count as 1/3, 1/3, 1/3 and 1, and infinite stages are refused" begin
    rng = Xoshiro(8)
    draw() = Q(rand(rng, -9:9)) / 7
    legs = map(1:4) do _
        electron, magnetic, gradient_rounding, inlet = draw(), draw(), draw(), (draw(), draw())
        (; electron, magnetic, ion = -electron - magnetic, gradient_rounding, inlet)
    end
    integral = H._open_hall_donor_work_integral(legs...)
    two = H._open_hall_donor_work_add(legs[1:2]...)
    for name in keys(integral)
        a, b, c, d = (getfield(leg, name) for leg in legs)
        @test getfield(integral, name) == (a .+ b .+ c) ./ 3 .+ d
        @test getfield(two, name) == a .+ b
    end
    large = ntuple(_ -> fill(floatmax(), 1, 1), 3)
    check_inputs(
        "affine_range" =>
            () -> H._open_hall_multidim_field_blend!(large, large, large, large, Q(1)),
        "donor_pressure_range" => () -> H._open_hall_multidim_pressure_store!([0.0], [Inf]),
    )
end

@testset "Linear heat in one row advances by the polynomial of the four legs" begin
    # At γ = 2 and without a flow, conduction and two finite baths change the pressures and the
    # bath energies E by a linear law y' = M*y. The legs give y the exact factor
    # 1 + z + z²/2 + z³/6 + z⁴/48 with z = h*M. All faces and spacings have the size 1.
    op, rng, V = MixedShockOperators((4, 1), (3.0, 1.0)), Xoshiro(5), [1 // 2, 1, 1, 1 // 2]
    p, n, κ, h = rand(rng, 4, 1), 1 .+ rand(rng, 4, 1), 3 / 4, 1 / 8
    faces = map((1 / 2, 1 / 4)) do coefficient
        (; coefficient, temperature = 2.0, heat_capacity = 4 * coefficient)
    end
    M = zeros(Rational{BigInt}, 6, 6)
    # Heat flows from the place i to j with the given rates for one unit of p or E.
    function connect!(i, j, from, to)
        size(k) = k <= 4 ? V[k] : 1
        M[i, i] -= from / size(i)
        M[j, i] += from / size(j)
        M[i, j] += to / size(i)
        M[j, j] -= to / size(j)
    end
    foreach(i -> connect!(i, i + 1, Q(κ) / Q(n[i]), Q(κ) / Q(n[i+1])), 1:3)
    for (side, i) in ((1, 1), (2, 4))
        g, C = Q(faces[side].coefficient), Q(faces[side].heat_capacity)
        connect!(i, 4 + side, g / Q(n[i]), g / C)
    end
    y, z = [Q.(p[:]); 4; 2], Q(h) .* M
    exact = y + z * (y + z * (y + z * (y + z * y / 8) / 3) / 2)

    conduction = H._open_hall_make_conduction(op, κ; planar = true)
    bath = H._open_hall_make_bath(faces, Float64; donor = true)
    thermal = (; faces = (1.0, 1.0), conduction, bath)
    st = (; op, model = (; closure = (; γ = 2.0)), thermal)
    geometry = H._open_hall_planar_geometry(st, (zeros(4, 1), zeros(4, 1), zeros(4, 1)), n)
    step = H._open_hall_planar_pressure_step(st, p, h, geometry, (Q(4), Q(2)))
    @test step.pressure[:] == H._from_exact.(Float64, exact[1:4])
    @test step.bath_energy == Tuple(exact[5:6])
    inward = step.bath.inward .- step.bath.outward
    flow = [inward[1]; step.conduction.forward - step.conduction.backward; -inward[2]]
    @test flow[1:4] - flow[2:5] == V .* (exact[1:4] - y[1:4])
    @test all(>=(0), [step.conduction.forward; step.conduction.backward])
end

# The heat of one leg of length h at γ = 2 in units of the pressure, and the state of the baths.
function heat_leg(op, p, n, h; B = nothing, law = nothing, faces = nothing, energies = nothing)
    graph = H._open_hall_pressure_graph(op)
    conduction = H._open_hall_make_conduction(op, law; donor_graph = graph)
    bath = H._open_hall_make_bath(faces, Float64; donor = true)
    st = (; op, model = (; closure = (; γ = 2.0)), thermal = (; conduction, bath))
    geometry = H._open_hall_multidim_thermal_geometry(st, graph, n)
    diffusion = H._open_hall_multidim_stage_diffusion(geometry.diffusion, p, B)
    exchange = H._open_hall_multidim_bath_step(geometry.bath, h)
    leg = (h, diffusion, energies, exchange, nothing, 1)
    heat, transfers, (receipt, closing) = H._open_hall_multidim_heat(st, p, graph, leg...)
    return (; heat..., transfers, conduction, receipt, closing)
end

# Every heat is rounded to 128 bits. The free flow α*p*sqrt(Θ/m) uses a root rounded downward.
near(a, b, scale) = abs(a - b) <= scale / big(2)^120
free_flow(α, m, p, Θ) = Q(α) * Q(p) * Q(Float64(sqrt(Θ / Q(m)), RoundDown))

@testset "The free flow of the warmer cell limits conduction, and a bath counts its heat" begin
    op, rng, h = grid(Float64), Xoshiro(21), Q(1 // 64)
    p, n = rand(rng, op.n...), 1 .+ rand(rng, op.n...)
    p[1:7:end] .= 0
    Θ, gain, loss = Q.(p) ./ Q.(n), zeros(Rational{BigInt}, op.n), zeros(Rational{BigInt}, op.n)
    κ, m, α, g = 3 / 4, 1 / 4, 1 / 8, 1 / 2
    for I in CartesianIndices(p), d = 1:3
        J = neighbor(op, I, d, 1)
        J === nothing && continue
        area, dx = volume(op, I) / width(op, I, d), Q(op.dx[d])
        q, hot = Q(κ) * (Θ[I] - Θ[J]) / dx, Θ[I] > Θ[J] ? I : J
        free = free_flow(α, m, p[hot], Θ[hot])
        heat = iszero(q) ? q : h * area * q * free / (free + abs(q))
        gain[I] -= heat / volume(op, I)
        gain[J] += heat / volume(op, J)
        # Without the limit, a cell loses at most this part of its heat to colder neighbors.
        foreach(K -> loss[K] += h * area * Q(κ) / dx / Q(n[K]) / volume(op, K), (I, J))
    end
    # The left bath has the temperature 1/4. It cools some cells of its face and heats others.
    face, V = Q(op.dx[2]) * Q(op.dx[3]), volume(op, CartesianIndex(1, 1, 1))
    received = h * face * Q(g) .* (1 // 4 .- Θ[1, :, :])
    gain[1, :, :] .+= received ./ V
    loss[1, :, :] .+= h * face * Q(g) / V ./ Q.(n[1, :, :])
    faces = ((coefficient = g, temperature = 1, heat_capacity = 4), nothing)
    bath = (; faces, energies = (Q(1), nothing))
    leg = heat_leg(op, p, n, h; law = (scalar = κ, electron_mass = m, alpha = α), bath...)
    @test all(near.(leg.gain, gain, maximum(abs, gain))) && leg.loss == vec(loss)
    @test minimum(received) < 0 < maximum(received)
    scale, (inward, outward) = sum(abs, received), (leg.receipt.inward, leg.receipt.outward)
    @test near(inward[1], sum(x -> max(x, 0), received), scale) && inward[2] == 0
    @test near(outward[1], sum(x -> max(-x, 0), received), scale) && outward[2] == 0
    @test leg.closing == (1 - inward[1] + outward[1], nothing)
    # The six cells of the face may not take the whole energy of the bath in one leg.
    drained = 4 / (6 * face * Q(g))
    @test_throws "donor_bath_bound" heat_leg(op, p, n, drained; bath...)
    @test heat_leg(op, p, n, drained * 99 // 100; bath...).closing[1] > 0
end

@testset "Tensor conduction is exact for quadratic temperatures and limited in each cell" begin
    op, rng, h = MixedShockOperators((3, 3, 3), (1.0, 3.0, 1.5)), Xoshiro(4), Q(1 // 8)
    fields, dx = (1.0, -0.5, 0.25), Q.(op.dx)
    B, n = map(b -> fill(b, op.n), fields), 1 .+ rand(rng, Bool, op.n) .* 1.0
    # Above the reference temperature the conductivity is constant,
    # K = κ⊥ + (κ∥ - κ⊥)*(b0^2 + B*B')/(b0^2 + B^2).
    law = (parallel = 1, perpendicular = 1 / 2, reference_temperature = 1, magnetic_scale = 1)
    total = 1 + sum(abs2, Q.(fields))
    K = [((d == e) * (total + 1) + Q(fields[d] * fields[e])) / 2total for d = 1:3, e = 1:3]
    # With the temperature 4 + r'*M*r the center gains div(K*grad(Θ)) = 2*sum(K.*M). A cell at
    # an x face gains the same if the temperature does not depend on x.
    for flat in (false, true)
        M = [flat && 1 in (d, e) ? 0 // 1 : d == e ? 1 // 2 : -1 // 4 for d = 1:3, e = 1:3]
        Θ = map(CartesianIndices(op.n)) do I
            r = [(I[d] - 2) * dx[d] for d = 1:3]
            4 + r' * M * r
        end
        gain = heat_leg(op, Float64.(Θ .* Q.(n)), n, h; B, law).gain
        for i in (flat ? (1:3) : (2:2))
            @test near(gain[i, 2, 2], 2h * sum(K .* M), 1)
        end
    end
    # Below the reference temperature the conductivity falls as Θ^(5/2), which is exact for
    # these squares. A link takes the mean of both cells.
    Θ = rand(rng, [1 / 16, 1 / 4, 1, 4], op.n)
    κ = map(x -> Q(min(x, 1)^2 * sqrt(min(x, 1))), Θ)
    leg = heat_leg(op, Θ .* n, n, h; B, law = merge(law, (; perpendicular = 1)))
    for ((i, j, d, e, _, measure), heat) in zip(leg.conduction.faces, leg.transfers)
        gradient = e == 0 ? (Q(Θ[i]) - Q(Θ[j])) / dx[d]^2 : Q(0)
        @test heat == h * measure * (κ[i] + κ[j]) / 2 * gradient
    end
    # All links share the free flow of the cell that they leave. Each of them carries the flux
    # density |heat|*length/measure, and lengths of diagonals are rounded upward.
    p = 4 .* rand(rng, op.n...)
    p[1:5:end] .= 0
    classical = heat_leg(op, p, n, h; B, law).transfers
    limited = heat_leg(op, p, n, h; B, law = merge(law, (electron_mass = 1 / 4, alpha = 1 / 8)))
    links = map(limited.conduction.faces, classical) do (i, j, d, e, _, measure), heat
        diagonal = e == 0 ? dx[d] : Q(Float64(sqrt(dx[d]^2 + dx[e]^2), RoundUp))
        return heat > 0 ? i : j, abs(heat) * diagonal / measure / h
    end
    sums = zeros(Rational{BigInt}, length(p))
    foreach(((hot, flux),) -> sums[hot] += flux, links)
    for ((hot, _), heat, unlimited) in zip(links, limited.transfers, classical)
        iszero(unlimited) && continue
        free = free_flow(1 / 8, 1 / 4, p[hot], Q(p[hot]) / Q(n[hot]))
        @test near(heat, unlimited * free / (free + sums[hot]), 1)
    end
    # A field between two axes needs links with negative weights if the cells are too long.
    oblique, law = map(b -> fill(b, op.n), (8.0, 8.0, 0.0)), merge(law, (; perpendicular = 0))
    @test_throws "donor_tensor_row" heat_leg(op, p, n, h; B = oblique, law)
end
