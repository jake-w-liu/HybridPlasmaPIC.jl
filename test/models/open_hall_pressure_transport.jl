# Donor transport of the electron pressure between the dual cells, with heat and a bath.
include("support/open_hall.jl")

# Both faces between the two layers of the third axis are physical.
grid(T) = MixedShockOperators((4, 3, 2), (T(1), T(2), T(3)))
width(op, I, d) = Q(d == 1 ? op.sbp.H[I[1]] : op.dx[d])
energy(op, p, γ) = total(I -> volume(op, I) * Q(p[I]), CartesianIndices(p)) / (γ - 1)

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
        p, u = rand(rng, T, op.n), triple(_ -> randn(rng, T, op.n))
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

# The heat of one leg of length h in units of the pressure, the heat of each link, and the baths.
function heat_leg(
    op,
    p,
    n,
    h;
    γ = 2.0,
    B = nothing,
    law = nothing,
    faces = nothing,
    energies = nothing,
)
    graph = H._open_hall_pressure_graph(op)
    conduction = H._open_hall_make_conduction(op, law; donor_graph = graph)
    bath = H._open_hall_make_bath(faces, eltype(p); donor = true)
    st = (; op, model = (; closure = (; γ)), thermal = (; conduction, bath))
    geometry = H._open_hall_multidim_thermal_geometry(st, graph, n)
    H._open_hall_check_bath_leg(geometry.bath, h)
    diffusion = H._open_hall_multidim_stage_diffusion(geometry.diffusion, p, B)
    leg = (h, diffusion, energies, geometry.bath, nothing, 1)
    heat, transfers, (receipt, closing) = H._open_hall_multidim_heat(st, p, graph, leg...)
    exact = [H._open_hall_donor_heat_exact(heat, i) for i in LinearIndices(p)]
    gain, loss = first.(exact), vec(last.(exact))
    transfers === nothing || (transfers = Q.(transfers))
    return (; heat, gain, loss, transfers, conduction, receipt, closing)
end

# Every cell first uses an approximate gain with an error bound, and an upper bound of its loss.
function check_bounds(leg)
    for (i, (gain, loss)) in enumerate(zip(leg.gain, leg.loss))
        pair, size, bound = H._open_hall_donor_heat(leg.heat, i)
        @test abs(sum(Q, pair) - gain) <= Q(size) / big(2)^95
        @test loss <= bound <= loss * (1 + 1e-9) + floatmin()
    end
end

@testset "A leg of the coupled model rounds each cell once and balances its work" begin
    for T in (Float32, Float64), scale in (1.0, 4.0 * floatmin(T))
        op, rng, γ, inflow = grid(T), Xoshiro(9), T(5 / 3), (T(2 / 5), T(0))
        sparse(size) = T.(size .* randn(rng, op.n...) .* (rand(rng, op.n...) .> 1 / 5))
        vector(size) = triple(_ -> sparse(size))
        pressure, opening, ui = abs.(sparse(scale)), abs.(sparse(scale)), vector(1 / 3)
        hall = (J = vector(1 / 4), ninv = T(1 / 2) .+ rand(rng, T, op.n), gradp = vector(scale))
        ions, drift = map(a -> Q.(a), ui), map(a -> Q.(a) .* Q.(hall.ninv), hall.J)
        electrons = map(.-, ions, drift)
        h = Q(1 // 96)
        law(u) = donor_leg(op, Q.(pressure), u, inflow, Q(γ), h)
        (moved, receipts), factors = law(electrons), H._open_hall_donor_factors(op, h)
        warm = heat_leg(op, pressure, 1 .+ rand(rng, T, op.n), h; γ, law = 1 / 7)
        out, stage = similar(pressure), (pressure, ui, hall, inflow)
        for (heat, start) in ((nothing, nothing), (warm.heat, nothing), (nothing, opening))
            H._open_hall_donor_cells!(out, stage..., γ, factors, heat, start)
            new = heat === nothing ? moved : moved .+ warm.gain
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
        stored = total(CartesianIndices(pressure)) do I
            h * volume(op, I) * total(d -> electrons[d][I] * Q(hall.gradp[d][I]), 1:3)
        end
        @test work.gradient_rounding == work.electron - stored
        # The magnetic field takes the average with two parts of the opening field, too.
        for size in (one(T), 4 * floatmin(T)), _ = 1:20
            a, b, rate = T.(size .* randn(rng, 3))
            mean = H._from_exact(T, (2 * Q(a) + Q(b) + Q(rate) / 64) / 3)
            @test H._open_hall_blend_value(a, b, Q(1 // 64), 1 / 64, rate) === mean
        end
    end
    # Halfway between two numbers, an error of any size decides about the rounding.
    for rest in (eps() / 2, -eps() / 4)
        @test !last(H._open_hall_donor_round(Float64, (1.0, rest), 1.0, nothing))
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
    broken = MixedShockOperators((3, 1), (1.5, 1.0))
    broken.sbp.H[1] = 1
    check_inputs(
        "norm cache changed" => () -> advance(hot, 1; op = broken),
        "step rejected: donor_transport_bound" => () -> advance(hot, nextfloat(1 / 2)),
        "step rejected: donor_pressure_range" => () -> advance(large, 1 / 4; inward...),
        "donor pressure crosses a finite" => () -> advance(column(NaN, 0, 0), 1),
        "electron velocity crosses a finite" =>
            () -> advance(hot, 1; u = (column(NaN, 0, 0), outward[2:3]...)),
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
    # The heat of a link counts in its own direction.
    heats = [H._short_heat(Q(rand(rng, -3:3)) / 7) for _ = 1:5, _ = 1:8]
    halves = map(k -> H._OpenHallStepHeat(ntuple(j -> heats[:, k+j], 4)), (0, 4))
    receipt, parts = H._open_hall_conduction_add(halves...), Q.(heats) .* [1 1 1 3 1 1 1 3] ./ 3
    @test receipt.forward == vec(sum(max.(parts, 0); dims = 2))
    @test receipt.backward == vec(sum(max.(-parts, 0); dims = 2))
    large = triple(_ -> fill(floatmax(), 1, 1))
    check_inputs(
        "affine_range" =>
            () -> H._open_hall_multidim_field_blend!(large, large, large, large, Q(1)),
        "donor_pressure_range" => () -> H._open_hall_multidim_pressure_store!([0.0], [Inf]),
    )
end

# Every heat keeps its first 128 bits. The free flow α*p*sqrt(Θ/m) uses a root rounded downward.
near(a, b, scale) = abs(a - b) <= scale / big(2)^120
function truncated(x)
    iszero(x) && return x
    unit = Q(2)^(exponent(BigFloat(abs(x))) - 127)
    return trunc(BigInt, x / unit) * unit
end
free_flow(α, m, p, Θ) = Q(α) * Q(p) * Q(Float64(sqrt(Θ / Q(m)), RoundDown))

@testset "Heat in one row takes the same four legs, and its baths keep short numbers" begin
    # At γ = 2 the heat q that enters a cell of the volume V adds q/V to its pressure. The
    # faces have the area 2, and the nodes have the distance 1/2.
    op, rng, V = MixedShockOperators((4, 1), (1.5, 2.0)), Xoshiro(5), [1 // 2, 1, 1, 1 // 2]
    p, n, κ, m, α = rand(rng, 4, 1), 1 .+ rand(rng, 4, 1), 3 / 4, 1 / 4, 1 / 8
    left = (coefficient = 1 / 2, temperature = 2.0, heat_capacity = 2.0)
    bath = (left, (coefficient = 1 / 4, temperature = 1 / 4, heat_capacity = 1.0))
    function model(law, n, baths = bath)
        conduction = H._open_hall_make_conduction(op, law; planar = true)
        reservoirs = H._open_hall_make_bath(baths, Float64; donor = true)
        thermal = (; faces = (1.0, 1.0), conduction, bath = reservoirs)
        st = (; op, model = (; closure = (; γ = 2.0)), thermal, ion_boundary = nothing)
        geometry = H._open_hall_planar_geometry(st, triple(_ -> zero(n)), n)
        return (p, energies, h) -> H._open_hall_planar_pressure_step(st, p, h, geometry, energies)
    end
    for law in (κ, (scalar = κ, electron_mass = m, alpha = α))
        # The state holds the pressures and both bath energies. Heat flows from the left bath
        # through the four cells to the right one.
        function leg(y)
            Θ, q = y[1:4] ./ Q.(n[:]), zeros(Rational{BigInt}, 5)
            q[1], q[5] = y[5] / 2 - Θ[1], (Θ[4] - y[6]) / 2
            for i = 1:3
                q[i+1], hot = 4 * Q(κ) * (Θ[i] - Θ[i+1]), Θ[i] > Θ[i+1] ? i : i + 1
                free = 2 * free_flow(α, m, y[hot], Θ[hot])
                law == κ || (q[i+1] *= free / (free + abs(q[i+1])))
            end
            heat = q ./ 16
            return y + [(heat[1:4] - heat[2:5]) ./ V; -heat[1]; heat[5]], heat
        end
        y = [Q.(p[:]); 4; 1 // 4]
        y1, a = leg(y)
        y2, b = leg(y1)
        y3, c = leg(y2)
        closing, d = leg((2y + y3) / 3)
        forward, backward = map((1, -1)) do sign
            one_way(heat) = max.(sign .* heat, 0)
            (one_way(a) + one_way(b) + one_way(c)) / 3 + one_way(d)
        end

        advance = model(law, n)
        step = advance(p, (y[5], y[6]), 1 / 8)
        (; inward, outward) = step.bath
        @test step.pressure[:] == H._from_exact.(Float64, closing[1:4])
        @test all(near.(step.bath_energy, Tuple(closing[5:6]), 4))
        @test all(near.([inward[1]; step.conduction.forward; outward[2]], forward, 1))
        @test all(near.([outward[1]; step.conduction.backward; inward[2]], backward, 1))
        # The exact energy of a bath must not need more and more digits.
        foreach(_ -> step = advance(step.pressure, step.bath_energy, 1 / 8), 1:3)
        @test maximum(E -> ndigits(denominator(E); base = 2), step.bath_energy) < 1000
    end
    # At κ = 1/4 and the density 1, the cell next to a single bath loses its heat at the rate
    # (4κ + 1)/V = 4. The rates of the other cells with the density 2 are 8κ/2 = 4κ/(2V) = 1. So
    # a leg may last 1/4.
    for order in (identity, reverse)
        density, energies = order([1.0, 2.0, 2.0, 2.0]), order((Q(4), nothing))
        limited = model(1 / 4, reshape(density, 4, 1), order((left, nothing)))
        @test all(>=(0), limited(p, energies, 1 / 2).pressure)
        @test_throws "donor_transport_bound" limited(p, energies, nextfloat(1 / 2))
    end
end

@testset "A cell may give away all of its energy in one leg, but not more" begin
    # The middle cell has the energy 2 and the heat capacity 10. With κ*h = 2 each link along x
    # carries the heat 2*2/1 * 1/5 = 4/5, and each link along y 2*1/2 * 1/5 = 1/5. Both numbers
    # are rounded, but their sum may not exceed the energy.
    op, p, still = MixedShockOperators((3, 3), (2.0, 6.0)), zeros(3, 3), triple(_ -> zeros(3, 3))
    p[2, 2] = 1
    function middle(p, h; u = still, law = nothing)
        heat = law === nothing ? nothing : heat_leg(op, p, fill(5.0, 3, 3), Q(h); law).heat
        stage = (p, u, (J = still, ninv = ones(3, 3), gradp = still), (0.0, 0.0))
        out, factors = similar(p), H._open_hall_donor_factors(op, Q(h))
        H._open_hall_donor_cells!(out, stage..., 2.0, factors, heat, nothing)
        return out[2, 2]
    end
    @test 0 <= middle(p, 1; law = 2.0) < 1e-37
    # The bound also holds for a uniform gas, which loses nothing.
    longer = 1 + 1 // big(2)^60
    @test_throws "donor_transport_bound" middle(ones(3, 3), longer; law = 2.0)
    # Electrons leave the cell with the speed 1/8 on both sides along x and 1/4 along y. In a
    # unit of time they take 2 * 1/8 / 1 + 2 * 1/4 / 2 = 1/2 of it, and the expansion of the
    # cell takes the same amount.
    flow = triple(_ -> zeros(3, 3))
    flow[1][1, 2], flow[1][3, 2], flow[2][2, 1], flow[2][2, 3] = -1 / 4, 1 / 4, -1 / 2, 1 / 2
    @test middle(p, 1; u = flow) == 0
    @test_throws "donor_transport_bound" middle(p, longer; u = flow)
end

@testset "The free flow of the warmer cell limits conduction, and a bath counts its heat" begin
    op, rng, h = grid(Float64), Xoshiro(21), Q(1 // 64)
    p, n = rand(rng, op.n...), 1 .+ rand(rng, op.n...)
    p[1:7:end] .= 0
    Θ, gain, loss = Q.(p) ./ Q.(n), zeros(Rational{BigInt}, op.n), zeros(Rational{BigInt}, op.n)
    κ, m, α, g = 3 / 4, 1 / 4, 1 / 8, 1 / 2
    links = Dict()
    for I in CartesianIndices(p), d = 1:3
        J = neighbor(op, I, d, 1)
        J === nothing && continue
        area, dx = volume(op, I) / width(op, I, d), Q(op.dx[d])
        q, hot = Q(κ) * (Θ[I] - Θ[J]) / dx, Θ[I] > Θ[J] ? I : J
        free = free_flow(α, m, p[hot], Θ[hot])
        heat = iszero(q) ? q : h * area * q * free / (free + abs(q))
        links[LinearIndices(p)[I], d] = truncated(heat)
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
    @test leg.transfers == [links[i, d] for (i, _, d, _) in leg.conduction.faces]
    @test all(near.(leg.gain, gain, maximum(abs, gain))) && leg.loss == vec(loss)
    check_bounds(leg)
    @test minimum(received) < 0 < maximum(received)
    scale, (inward, outward) = sum(abs, received), (leg.receipt.inward, leg.receipt.outward)
    @test near(inward[1], total(x -> max(x, 0), received), scale) && inward[2] == 0
    @test near(outward[1], total(x -> max(-x, 0), received), scale) && outward[2] == 0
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
    square = 1 + sum(abs2, Q.(fields))
    K = [((d == e) * (square + 1) + Q(fields[d] * fields[e])) / 2square for d = 1:3, e = 1:3]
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
    # these squares. A link takes the mean of both cells, and both can lose heat through it.
    Θ = rand(rng, [1 / 16, 1 / 4, 1, 4], op.n)
    κ = map(x -> Q(min(x, 1)^2 * sqrt(min(x, 1))), Θ)
    leg = heat_leg(op, Θ .* n, n, h; B, law = merge(law, (; perpendicular = 1)))
    loss, cells = zeros(Rational{BigInt}, length(n)), CartesianIndices(n)
    for ((i, j, d, e, _, measure), heat) in zip(leg.conduction.faces, leg.transfers)
        conductance = e == 0 ? h * measure * (κ[i] + κ[j]) / 2 / dx[d]^2 : Q(0)
        @test heat == conductance * (Q(Θ[i]) - Q(Θ[j]))
        foreach(k -> loss[k] += conductance / Q(n[k]) / volume(op, cells[k]), (i, j))
    end
    @test leg.loss == loss
    check_bounds(leg)
    # In other fields, temperatures and densities every heat holds the first 128 bits of the
    # law. A diagonal takes the part of the conductivity with its own sign.
    law, b0, Θ0 = merge(law, (reference_temperature = 3 / 2, magnetic_scale = 3 / 4)), 3 / 4, 3 / 2
    B, n = map(b -> b .* (0.8 .+ 0.4 .* rand(rng, op.n...)), fields), 1 .+ rand(rng, op.n...)
    p = 4 .* rand(rng, op.n...)
    p[1:5:end] .= 0
    Θ = Q.(p) ./ Q.(n)
    function strength(i, d, e, direction)
        b, t = [Q(B[c][i]) for c = 1:3], Θ[i] / Q(Θ0)
        cold = t < 1 ? t^2 * Q(Float64(sqrt(t), RoundDown)) : Q(1)
        part(d, e) =
            cold * ((d == e) + ((d == e) * Q(b0)^2 + b[d] * b[e]) / (Q(b0)^2 + sum(abs2, b))) / 2 /
            dx[d] / dx[e]
        e == 0 || return max(0, direction * part(d, e))
        return part(d, d) - sum(abs(part(d, c)) for c = 1:3 if c != d)
    end
    full = heat_leg(op, p, n, h; B, law)
    classical = map(full.conduction.faces) do (i, j, d, e, direction, measure)
        mean = (strength(i, d, e, direction) + strength(j, d, e, direction)) / 2
        return truncated(h * measure * mean * (Θ[i] - Θ[j]))
    end
    @test full.transfers == classical
    check_bounds(full)
    # All links share the free flow of the cell that they leave. Each of them carries the flux
    # density |heat|*length/measure, and lengths of diagonals are rounded upward.
    limited = heat_leg(op, p, n, h; B, law = merge(law, (electron_mass = 1 / 4, alpha = 1 / 8)))
    links = map(limited.conduction.faces, classical) do (i, j, d, e, _, measure), heat
        diagonal = e == 0 ? dx[d] : Q(Float64(sqrt(dx[d]^2 + dx[e]^2), RoundUp))
        return heat > 0 ? i : j, abs(heat) * diagonal / measure / h
    end
    sums = zeros(Rational{BigInt}, length(p))
    foreach(((hot, flux),) -> sums[hot] += flux, links)
    @test limited.transfers == map(links, classical) do (hot, _), heat
        iszero(heat) && return heat
        free = free_flow(1 / 8, 1 / 4, p[hot], Θ[hot])
        return truncated(heat * free / (free + sums[hot]))
    end
    # A field between two axes needs links with negative weights if the cells are too long.
    oblique, law = map(b -> fill(b, op.n), (8.0, 8.0, 0.0)), merge(law, (; perpendicular = 0))
    @test_throws "donor_tensor_row" heat_leg(op, p, n, h; B = oblique, law)
end
