# The open Hall model with donor transport of the electron pressure, limited heat and baths.
include("support/open_hall.jl")

# The cells have the sizes 1/2 and 2 and the volume 1, and both x faces cut theirs in half.
# With two cells across, every transverse derivative vanishes, but electrons and heat cross
# both faces between the rows.
const DX, VOLUME = derivative(5, 1 / 2), [1 / 2, 1, 1, 1, 1 / 2]
const γ, INFLOW, RTOL = 3 / 2, (5 / 4, 3 / 4), 1e-4

# The first model has one row and one conductivity. The second one has two rows, conducts heat
# better along the magnetic field and limits it. In both, the right bath is cold and warms up.
const CASES = (
    planar = (
        electron_pressure_transport = :planar_donor,
        electron_conductivity = 1 / 8,
        electron_thermal_bath = (
            (coefficient = 1 / 2, temperature = 2.0, heat_capacity = 2.0),
            (coefficient = 1 / 4, temperature = 1 / 8, heat_capacity = 1.0),
        ),
    ),
    tensor = (
        electron_pressure_transport = :multidimensional_donor,
        electron_conductivity = (
            parallel = 1 / 4,
            perpendicular = 1 / 16,
            reference_temperature = 5 / 4,
            magnetic_scale = 1 / 2,
            electron_mass = 1 / 4,
            alpha = 1 / 8,
        ),
        electron_thermal_bath = (
            nothing,
            (coefficient = 1 / 2, temperature = 1 / 8, heat_capacity = 1.0),
        ),
    ),
)
across(name) = name == :planar ? 1 : 2

# Four ions sit between the nodes of each row, and one near each wall will reach it. One cell
# holds no heat at all.
function ready(name; speed = 1, options...)
    ny = across(name)
    count = 4ny + 2
    ps = ParticleSet{2,Float64}(count; q = 2, m = 4)
    ps.x[1] .= [mod.(0:(count-3), 4) .+ 1 / 2; 1 / 64; 4 - 1 / 64] ./ 2
    ps.x[2] .= 2 .* [div.(0:(count-3), 4); 0; ny - 1]
    foreach((v, c) -> v .= speed .* sin.(c .* (1:count) .+ 4) ./ 2, ps.v, 1:3)
    ps.v[1][(end-1):end] .= speed .* (-1, 5 / 4)
    ps.weight .= [(3 .+ cos.(1:(count-2))) ./ 8; 1 / 16; 1 / 16]
    wave = [1 + cos(i + j) / 4 for i = 1:5, j = 1:ny]
    pe = [i == 3 && j == 1 ? 0.0 : 1 + sin(2i + j) / 4 for i = 1:5, j = 1:ny]
    defaults = (
        # The generators keep their state in different ways, which matters for restarts.
        rng = name == :tensor ? MersenneTwister(4) : Xoshiro(4),
        B = (zero(wave), wave ./ 2, wave),
        pe,
        electron_inflow_pressure = INFLOW,
        field_rtol = 1e-6,
        pressure_rtol = RTOL,
        max_levels = 3,
        max_births = 0,
        max_particles = count,
        max_draws = 0,
    )
    op, physics = MixedShockOperators((5, ny), (2.0, 2.0ny)), HybridModel(EvolvingElectrons(γ))
    options = (; defaults..., CASES[name]..., options...)
    st = OpenHallHybrid(op, physics, [ps], [(CLOSED, CLOSED)]; options...)
    return init!(st, [ps]), [ps]
end
advance!(st, species) = foreach(h -> step!(st, species, h), (1 / 8, 1 / 16))

function join_numbers(@nospecialize(groups...))
    list = Float64[]
    for group in groups, part in group
        append!(list, part)
    end
    return list
end

# The cells on both sides of each face and its axis: the faces in each row, then the faces
# from each row to the next one.
function faces(ny)
    list = []
    for j = 1:ny, i = 1:4
        push!(list, (CartesianIndex(i, j), CartesianIndex(i + 1, j), 1))
    end
    for j = 1:ny, i = 1:5
        ny == 2 && push!(list, (CartesianIndex(i, j), CartesianIndex(i, 3 - j), 2))
    end
    return list
end

# The conductivity along x and y. In the second model it falls as Θ^(5/2) below 5/4. The heat
# at right angles to the field B shrinks from 1/4 towards 1/16 by the factor b²/(b² + B²) with
# b = 1/2.
function conductivity(name, Θ, By, Bz)
    name == :planar && return 1 / 8, 1 / 8
    strength, total = min(1, Θ / (5 / 4))^(5 / 2), 1 / 4 + By^2 + Bz^2
    along(square) = strength * (1 / 16 + 3 / 16 * (1 / 4 + square) / total)
    return along(0), along(By^2)
end

# The size of a face and the distance of the nodes on both sides, along x and between the rows.
area(I, axis) = axis == 1 ? 2 : VOLUME[I[1]] / 2
const DISTANCE = (1 / 2, 2)

# The rates of all numbers that a step changes: By, Bz, the work J*E and the outward Poynting
# flux, the pressure, the energy of both baths, and the receipts of the electrons.
function rates(name, f, y)
    n, u, ny, m = f.n, f.ui, across(name), 5across(name)
    grid(k) = reshape(y[(k+1):(k+m)], 5, ny)
    By, Bz, p = grid(0), grid(m), grid(2m + 2)
    Θ, slope, change, heat = p ./ n, DX * Bz, zeros(5, ny), zeros(5, ny)
    work, inlet, enthalpy, inward, outward = 0.0, zeros(2), zeros(2), zeros(2), zeros(2)

    # Heat q that moves from the temperature a to b produces the entropy q*(1/b - 1/a). If
    # the receiver has no heat at all, only its amount and the finite part -q/a are counted.
    entropy = zeros(4, 3)
    function produce!(k, q, a, b)
        iszero(q) && return
        q, a, b = abs(q), max(a, b), min(a, b)
        gain = b > 0 ? (q, q * (1 / b - 1 / a), 0, q * (1 / b - 1 / a)) : (q, 0, q, -q / a)
        entropy[:, k] .+= gain
    end

    # Electrons with the velocity ue = u - J/n take the pressure from the cell that they
    # leave. The current is J = (0, -Bz', By').
    ue(I, axis) = axis == 1 ? u[1][I] : u[2][I] + slope[I] / n[I]
    fluxes, leaving = Float64[], zeros(5, ny)
    for (I, J, axis) in faces(ny)
        flow = area(I, axis) * (ue(I, axis) + ue(J, axis)) / 2
        donor = flow > 0 ? p[I] : p[J]
        change[I] -= flow * (donor + (γ - 1) * p[I])
        change[J] += flow * (donor + (γ - 1) * p[J])
        work += flow * (p[J] - p[I])
        κ = [conductivity(name, Θ[K], By[K], Bz[K])[axis] for K in (I, J)]
        push!(fluxes, sum(κ) / 2 * (Θ[I] - Θ[J]) / DISTANCE[axis])
        leaving[fluxes[end] > 0 ? I : J] += abs(fluxes[end])
    end
    # In the second model the free flow α*p*sqrt(Θ/m) of the warmer cell limits the sum of all
    # heat fluxes that leave it.
    forward, backward = Float64[], Float64[]
    for ((I, J, axis), flux) in zip(faces(ny), fluxes)
        hot = flux > 0 ? I : J
        free = p[hot] * sqrt(Θ[hot]) / 4
        limit = name == :planar || iszero(flux) ? 1 : free / (free + leaving[hot])
        q = area(I, axis) * flux * limit
        heat[I] -= q
        heat[J] += q
        push!(forward, max(q, 0))
        push!(backward, max(-q, 0))
        produce!(1, q, Θ[I], Θ[J])
    end
    for (side, i, normal) in ((1, 1, -1), (2, 5, 1)), j = 1:ny
        flow = 2 * normal * u[1][i, j]
        donor = flow > 0 ? p[i, j] : INFLOW[side]
        change[i, j] -= flow * (donor + (γ - 1) * p[i, j])
        inlet[side] += flow * (donor - p[i, j])
        enthalpy[side] += γ / (γ - 1) * flow * donor
        bath = CASES[name].electron_thermal_bath[side]
        bath === nothing && continue
        warmth = y[3m+2+side] / bath.heat_capacity
        q = 2 * bath.coefficient * (warmth - Θ[i, j])
        heat[i, j] += q
        inward[side] += max(q, 0)
        outward[side] += max(-q, 0)
        produce!(side + 1, q, warmth, Θ[i, j])
    end

    flux = u[1] .* (By .^ 2 .+ Bz .^ 2)
    current = -sum(VOLUME .* u[1] .* (By .* (DX * By) .+ Bz .* slope))
    poynting = 2 * (sum(flux[5, :]) - sum(flux[1, :]))
    field = (-DX * (u[1] .* By), -DX * (u[1] .* Bz), current, poynting)
    state = ((change .+ (γ - 1) .* heat) ./ VOLUME, outward - inward)
    receipts = (work + sum(inlet), enthalpy, inward, outward, forward, backward, entropy, inlet)
    return join_numbers(field, state, receipts)
end

# The pressure takes four legs over half of the step, and the last one starts from the mean
# (2*y(0) + y(3))/3. So does the magnetic field of the second model. That of the first one
# takes a classical Runge-Kutta step.
function advance(name, f, y, h)
    rate(y) = rates(name, f, y)
    leg(y) = y + h / 2 * rate(y)
    new = leg((2y + leg(leg(leg(y)))) / 3)
    if name == :planar
        a = rate(y)
        b = rate(y + h / 2 * a)
        c = rate(y + h / 2 * b)
        d = rate(y + h * c)
        endpoint = y + h / 6 * (a + 2b + 2c + d)
        new[1:12] = endpoint[1:12]
    end
    return new
end

# The same numbers from the state, the report and the diagnostics of the model.
entropies(x) = (x.gross_heat, x.warm_production, x.cold_heat, x.regular_part)
energies(e) = [pool === nothing ? 0 // 1 : pool.energy for pool in e.bath.finite_reservoirs]
function reported(st, e)
    field, heat, bath = st.last_report.field, e.history.last, e.bath.history.last
    links, count = e.conduction.history.last, length(faces(size(st.fields.n, 2)))
    state = (st.fields.B[2:3]..., field.current_work, field.outward_poynting, st.fields.pe)
    receipts = (heat.pressure_work, heat.outward_enthalpy, bath.inward, bath.outward)
    heats = (links.forward[1:count], links.backward[1:count])
    entropy = (entropies(e.donor_entropy.interior), map(entropies, e.donor_entropy.faces)...)
    inlet = haskey(e, :donor_pressure_work) ? (e.donor_pressure_work.inlet,) : ()
    return join_numbers(state, energies(e), receipts, heats, entropy, inlet)
end

internal(p) = sum(Q.(VOLUME) .* Q.(p)) / (Q(γ) - 1)
# All numbers of the last step or of all steps, as far as the model has these receipts.
function ledgers(e, part)
    kept = filter(!isnothing, [e, get(e, :bath, nothing), get(e, :conduction, nothing)])
    return last.(contents(map(x -> getfield(x.history, part), kept)...))
end

@testset "Pressure, heat and entropy follow the donor equations: $name" for name in keys(CASES)
    st, species = ready(name)
    ny, pools, totals = across(name), [name == :planar ? 4.0 : 0.0, 1 / 8], nothing
    links = faces(ny)
    start = open_hall_diagnostics(st; donor_entropy = true).electron_pressure
    @test start.donor_entropy === get(start, :donor_pressure_work, nothing) === nothing
    for (h, level) in ((1 / 8, 1), (1 / 16, 0))
        f0 = deepcopy(st.fields)
        y = [f0.B[2][:]; f0.B[3][:]; 0; 0; f0.pe[:]; pools; zeros(21 + 2 * length(links))]
        pressure(y) = (y[(10ny+3):(15ny+2)],)
        runs = map(0:level) do k
            segments((y, h) -> advance(name, f0, y, h), pressure, y, h, k, RTOL)
        end
        @test [run.failed for run in runs] == (level == 1 ? [1, 0] : [0])
        y, worst = last(runs).fine, last(runs).worst
        pools = y[(15ny+3):(15ny+4)]

        step!(st, species, h)
        r, f, d = st.last_report, st.fields, open_hall_diagnostics(st; donor_entropy = true)
        # A segment takes 11 rates and 12 projections, and only 8 after a rejected level.
        counts = level == 1 ? (30, 32) : (11, 12)
        @test (r.level, r.rhs_evaluations, r.field_projections) == (level, counts...)
        e = d.electron_pressure
        heat, bath, ledger = e.history.last, e.bath.history.last, e.conduction.history.last
        list = reported(st, e)
        @test near(list, y[1:length(list)])
        @test near((e.history.error, e.history.tolerance), worst)

        # The stored energies are rounded, and the ledgers collect the differences.
        outward = sum(heat.outward_enthalpy) + sum(bath.outward) - sum(bath.inward)
        rounding = heat.spatial_defect + heat.rk_defect
        @test heat.delta_energy == internal(f.pe) - internal(f0.pe)
        @test heat.delta_energy == heat.pressure_work - outward + rounding
        residual = first(r.energy_change) - r.event_energy + r.field.outward_poynting + outward
        @test r.energy_residual == (residual, residual)
        @test e.bath.energy_with_plasma == first(d.total_energy_interval) + sum(energies(e))
        totals = totals === nothing ? ledgers(e, :last) : totals .+ ledgers(e, :last)
        @test ledgers(e, :cumulative) == totals
        if name == :tensor
            work = e.donor_pressure_work
            @test (work.magnetic, work.ion) == (0, -work.electron)
            @test heat.spatial_defect == work.gradient_rounding
            @test heat.pressure_work == work.electron + sum(work.inlet) - work.gradient_rounding
        end

        # The heat of a link leaves one cell and enters the other one.
        for part in (:last, :cumulative)
            sums, receipt = getfield(e.conduction, part), getfield(e.conduction.history, part)
            heating, cooling = zeros(Rational{BigInt}, 5ny), zeros(Rational{BigInt}, 5ny)
            for ((I, J, _), there, back) in zip(links, receipt.forward, receipt.backward)
                i, j = LinearIndices((5, ny))[[I, J]]
                heating[j] += there
                cooling[i] += there
                heating[i] += back
                cooling[j] += back
            end
            @test sums.face_transfer == receipt.forward - receipt.backward
            @test (sums.nodal_heating[:], sums.nodal_cooling[:]) == (heating, cooling)
            @test sums.nodal_net_heat[:] == heating - cooling
        end

        # Only the first step brings heat into a cell that has none.
        parts, total = (e.donor_entropy.interior, e.donor_entropy.faces...), e.donor_entropy.total
        @test entropies(total) == map(+, map(entropies, parts)...)
        @test total.production == (level == 1 ? :positive_infinity : total.regular_part)
    end
    # The diagnostics repeat the parameters of the heat.
    e, given = open_hall_diagnostics(st).electron_pressure, CASES[name]
    @test (e.inflow_pressure, e.bath.faces) == (INFLOW, given.electron_thermal_bath)
    @test e.conduction.coefficient == given.electron_conductivity
    cap = name == :tensor ? (electron_mass = 1 / 4, alpha = 1 / 8) : nothing
    @test get(e.conduction, :saturation, nothing) == cap
end

@testset "On a single row both schemes move the same heat, also without conduction or a bath" begin
    # They advance the magnetic field in different ways, so there is none.
    B = ntuple(_ -> zeros(5, 1), 3)
    for heat in ((;), (; electron_conductivity = nothing), (; electron_thermal_bath = nothing))
        runs = map((:planar_donor, :multidimensional_donor)) do electron_pressure_transport
            st, _ = ready(:planar; B, electron_pressure_transport, heat...)
            e = open_hall_diagnostics(step!(st, 1 / 16)).electron_pressure
            return st.fields.pe, ledgers(e, :last)
        end
        @test near(runs...)
    end
end

@testset "Heat links name their cells, and diagonal ones rest in a transverse field" begin
    st, species = ready(:tensor)
    advance!(st, species)
    (; links, history) = open_hall_diagnostics(st).electron_pressure.conduction
    offsets = [fill((1, 0), 8); fill((0, 1), 10); fill((1, -1), 8); fill((1, 1), 8)]
    @test [link.offset for link in links] == offsets
    for (; origin, destination, offset) in links
        @test Tuple(destination) == (origin[1] + offset[1], mod1(origin[2] + offset[2], 2))
    end
    @test all(iszero, history.cumulative.forward[19:end])
    @test all(iszero, history.cumulative.backward[19:end])
end

# A single row turns the multidimensional scheme into the planar one.
const NO_HEAT = (
    electron_pressure_transport = :multidimensional_donor,
    electron_conductivity = nothing,
    electron_thermal_bath = nothing,
)

@testset "Nothing changes at rest and at one temperature, with and without a field" begin
    function check_rest(name, field, pe; options...)
        B = map(b -> fill(field * b, size(pe)), (0.0, 1 / 2, 1.0))
        st, species = ready(name; speed = 0, B, pe, options...)
        step!(st, species, 1 / 8)
        e = open_hall_diagnostics(st).electron_pressure
        @test (st.fields.B, st.fields.pe) == (B, pe)
        @test st.last_report.error == e.history.error == 0
        @test H._validate_checkpoint_state(H._checkpoint_state(st, species), st) === nothing
        return e
    end
    warm = (coefficient = 1 / 2, temperature = 1.0, heat_capacity = 1.0)
    for name in keys(CASES), field in (0, 1)
        bath = map(face -> face === nothing ? nothing : warm, CASES[name].electron_thermal_bath)
        n = copy(first(ready(name)).fields.n)
        e = check_rest(name, field, n; electron_thermal_bath = bath)
        @test energies(e) == [name == :planar, 1]
    end
    check_rest(:planar, 0, zeros(5, 1); NO_HEAT...)
end

@testset "Without heat the pressure takes two steps of the public transport function" begin
    st, species = ready(:planar; NO_HEAT...)
    p, u = copy(st.fields.pe), map(copy, st.fields.ui)
    step!(st, species, 1 / 16)
    for _ = 1:2
        options = (adiabatic_index = γ, electron_inflow_pressure = INFLOW)
        p = open_hall_pressure_transport(st.op, p, u, 1 / 32; options...).pressure
    end
    @test st.last_report.level == 0 && st.fields.pe == p
    @test H._validate_checkpoint_state(H._checkpoint_state(st, species), st) === nothing
end

in_bath(change, path...) = damage(change, :bath_history, path...)
in_links(change, path...) = damage(change, :conduction_history, path...)
in_row(change, path...) = damage(change, :planar_pressure_witness, path...)
in_grid(change, path...) = damage(change, :multidim_pressure_witness, path...)
# The same change of the last step and of the total, and heat that flows forth and back.
both(history, change, path...) =
    in_order(history(change, :last, path...), history(change, :cumulative, path...))
bath_exchange(k) = in_order(both(in_bath, up, :inward, k), both(in_bath, up, :outward, k))
link_exchange(k) = in_order(both(in_links, up, :forward, k), both(in_links, up, :backward, k))

# Faster electrons or fewer of them make the saved step too long: first for the pressure, and
# then only for the energy of the bath.
const DAMAGED = (
    planar = [
        "invalid or unordered" => in_bath(negative, :last, :inward, 1),
        "invalid or unordered" => in_bath(negative, :last, :outward, 2),
        "invalid or unordered" => in_bath(up, :last, :inward, 1),
        "invalid or unordered" => in_bath(up, :last, :outward, 2),
        # The left bath starts with the energy 4, and some is left before and after a step.
        "needs positive accepted energies" => both(in_bath, x -> x + 9, :inward, 1),
        "needs positive accepted energies" => in_order(
            both(in_bath, x -> x + 9, :outward, 1),
            in_bath(x -> x + 5, :cumulative, :inward, 1),
        ),
        "invalid link energy" => in_links(negative, :last, :forward, 1),
        "exceeds its cumulative link receipt" => in_links(up, :last, :forward, 1),
        "exceeds its cumulative link receipt" => in_links(up, :last, :backward, 1),
        "donor pressure crosses a finite" => in_row(_ -> NaN, :opening_pressure, 1),
        "donor velocity crosses a finite" => in_row(_ -> NaN, :opening_velocity_x, 3),
        "donor density crosses a finite" => in_row(_ -> NaN, :opening_density, 1),
        "must be nonnegative" => in_row(-, :opening_pressure, 1),
        "requires positive density at its floor" => in_row(zero, :opening_density, 1),
        "energy differs from the preceding" => in_row(up, :opening_pressure, 1),
        "replay rejected its pressure step" => in_row(_ -> 1e9, :opening_velocity_x, 3),
        "failed pressure discrepancy gate" => in_row(_ -> 4.0, :opening_velocity_x, 3),
        "failed bath discrepancy gate" => in_row(_ -> 0.26, :opening_density, 5),
        "work differs from its donor replay" => in_row(x -> x + 1e-9, :opening_velocity_x, 3),
        "face heat differs from its donor replay" => link_exchange(1),
        "reservoir energies or heat differ" => bath_exchange(1),
    ],
    tensor = [
        "donor data crosses a finite" => in_grid(_ -> NaN, :opening_velocity, 1, 3),
        "outside its domain" => in_grid(-, :opening_pressure, 1),
        "outside its domain" => in_grid(zero, :opening_density, 1),
        "gradient work must balance" => in_grid(up, :pressure_work, :electron),
        "opening donor energy differs" => in_grid(up, :opening_pressure, 1),
        "rejected a saved stage" => in_grid(_ -> 1e9, :opening_velocity, 1, 3),
        "failed its accepted discrepancy gates" => in_grid(_ -> 4.0, :opening_velocity, 1, 3),
        "failed its accepted bath discrepancy" => in_grid(_ -> 3 / 8, :opening_density, 5),
        "work differs from accepted replay" => in_grid(x -> x + 1e-9, :opening_velocity, 1, 3),
        "face heat differs from its accepted" => link_exchange(1),
        "bath energy or heat differs" => bath_exchange(2),
        "insulated open Hall donor bath" => bath_exchange(1),
    ],
)

@testset "Restarts continue exactly, and damaged files are refused: $name" for name in keys(CASES)
    check_restart(() -> ready(name), advance!; refused = DAMAGED[name])
end

@testset "Damaged files from the start and from the first step are refused" begin
    saved(st) = H._checkpoint_state(st, st.owners)
    load(change, st) = () -> H._validate_checkpoint_state(change(saved(st)), st)
    messages = (
        planar = ("carries an opening witness", "needs its latest opening witness"),
        tensor = ("has no opening donor witness", "its latest multidimensional donor witness"),
    )
    for name in keys(CASES)
        seed, st = first(ready(name)), first(ready(name))
        step!(st, 1 / 8)
        check, saved_witness = H._open_hall_validate_donor_witness, H._open_hall_donor_witness(st)
        (; bath, conduction) = st.thermal
        check_inputs(
            "donor bath carries heat" => load(both(in_bath, up, :inward, 2), seed),
            "donor heat receipts must be zero" => load(both(in_links, up, :forward, 1), seed),
            "equal its cumulative heat" => load(in_bath(up, :cumulative, :inward, 2), st),
            "cumulative link receipt" => load(in_links(up, :cumulative, :forward, 1), st),
            "requires a nonnegative Int step" => () -> check(seed, nothing, -1),
            messages[name][1] => () -> check(seed, saved_witness, 0),
            messages[name][2] => () -> check(seed, nothing, 1),
            "requires its oriented heat history" =>
                () -> H._open_hall_validate_conduction_history(conduction, nothing, 1, st.op),
            "requires a completed heat history" =>
                () -> H._open_hall_validate_bath_history(bath, nothing, 1),
        )
    end
end

@testset "A step that would empty a cell or a bath in one leg is refused" begin
    for (name, coefficient) in ((:planar, 1 / 4), (:tensor, 1 / 8))
        @test obstacle(ready(name; max_levels = 0)..., 3 / 4).reason == :donor_transport_bound
        # In a leg of the length 1/16 the bath gives away all of its heat through its faces of
        # the size 2.
        heat_capacity = across(name) * coefficient / 8
        right = (; coefficient, temperature = 1 / 8, heat_capacity)
        electron_thermal_bath = (CASES[name].electron_thermal_bath[1], right)
        weak = ready(name; max_levels = 0, electron_thermal_bath)
        @test obstacle(weak..., 1 / 8).reason == :donor_bath_bound
    end
end

@testset "Invalid arguments, link tables and heat flows are refused" begin
    row, grid = MixedShockOperators((5, 1), (4.0, 1.0)), MixedShockOperators((5, 2), (4.0, 2.0))
    function thermal(op; faces = INFLOW, conductivity = nothing, bath = nothing, relax = nothing)
        options = (conductivity, bath, relax, :multidimensional_donor)
        return H._open_hall_make_thermal(op, faces, 1e-6, 0.0, options...)
    end
    endless, relaxation = (coefficient = 1.0, temperature = 1.0), (rate = 1.0, temperature = 1.0)
    scalar = thermal(grid; conductivity = 1.0)
    tensor = thermal(grid; conductivity = CASES.tensor.electron_conductivity)
    pop!(tensor.conduction.faces)
    # Electrons may also enter without any pressure.
    plain = thermal(grid; faces = (0.0, 0.0))
    function topology(pressure, work)
        st = (; op = grid, thermal = pressure)
        return () -> H._open_hall_validate_conduction_topology(st, work)
    end
    links(face; shape = (2, 2)) = () -> H._open_hall_heat_links([(face..., Q(1))], shape)
    receipt = H._OpenHallPlanarHeatLedger([Q(1)], [Q(0)])
    check_inputs(
        "must be nonnegative and finite" => () -> thermal(row; faces = (1, -1)),
        "must be nonnegative and finite" => () -> thermal(row; faces = (NaN, 1)),
        "disappears at grid precision" => () -> thermal(row; faces = (big"1e-400", 1)),
        "does not support a thermostat" => () -> thermal(row; relax = relaxation),
        "requires finite-capacity Robin faces" => () -> thermal(row; bath = (endless, nothing)),
        "seed must be nonnegative" => () -> ready(:planar; pe = fill(-1.0, 5, 1)),
        "requires its donor graph's face table" => topology(plain, scalar.conduction),
        "tensor heat requires its donor graph" => topology(thermal(row), tensor.conduction),
        "link table differs from its graph" => topology(plain, tensor.conduction),
        "has an invalid axis" => links((1, 2, 3)),
        "has an invalid offset" => links((1, 2, 1, 1, 1)),
        "has an invalid offset" => links((1, 2, 1, 2, 0)),
        "has invalid grid endpoints" => links((1, 1, 1)),
        "has invalid grid endpoints" => links((0, 1, 1)),
        "has invalid grid endpoints" => links((1, 5, 1)),
        "crosses a singleton axis" => links((1, 2, 2); shape = (2, 1)),
        "disagrees with its grid endpoints" => links((1, 3, 1)),
        "differs from its link table" => () -> H._open_hall_heat_summary(receipt, [], (2,)),
        "from a warmer to a cooler node" =>
            () -> H._open_hall_entropy_transfer!(H._OpenHallEntropySum(), 1, 2, Q(1), 1),
    )
end

@testset "A specular wall keeps the electrons in the domain" begin
    closed = (; electron_conductivity = nothing, electron_thermal_bath = nothing)
    for name in keys(CASES)
        st, species = ready(name; closed..., ion_boundary = (:specular, :specular))
        # The ions in front of both walls move, which does not carry electrons through them.
        @test all(i -> maximum(abs, st.fields.ui[1][i, :]) > 1e-2, (1, 5))
        internal(p) = sum(VOLUME .* p) / (γ - 1)
        before = internal(st.fields.pe)
        step!(st, species, 1 / 16)
        @test st.last_report.electron_enthalpy == (0, 0)
        # Without other sources, only the work of the pressure changes the energy.
        ledger = st.thermal.history[].last
        @test internal(st.fields.pe) - before ≈ Float64(ledger.pressure_work) atol = 1e-12
        open, ions = ready(name; closed...)
        step!(open, ions, 1 / 16)
        @test abs(first(open.last_report.electron_enthalpy)) > 1e-3
    end
end
