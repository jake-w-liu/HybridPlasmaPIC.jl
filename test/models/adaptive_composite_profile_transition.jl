# Adaptive electrostatic particles while the mesh, the voltages, the flux through insulated
# walls and the material change between the steps.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const GROUNDED, INSULATED = (:grounded, :grounded), (:insulated, :insulated)
const PLATES = (:grounded, :insulated)

# All particles stay in the quarter [0, 1/2]² of the box [0, 2]² with 2×2 cells. Voltages on
# the walls give the potential c x y + γ x, and the flux through insulated walls gives the
# displacement d - b (y, x). Between two plates, the flux d₂ gives the fan below on the mesh of
# four cells. Only the grounded box holds charges. With s = Σ Q x y, they add g s x y / ε. On
# four cells, the only free vertex has the stiffness 8/3, so that g = 3/8. This remains if two
# opposite cells without charges are split, because x y is harmonic. If the cell at the origin
# is split, its center and the center of the box have the stiffness [8/3 -2/3; -2/3 17/6], and
# g is 16 times the first element of the inverse, which is 51/8.
const START = (; walls = GROUNDED, c = 0.0, γ = 0.0, b = 0.0, d = [0.0, 0.0], ε = 1.0, g = 3 / 8)
const COARSE, FINE = ((0, (1, 2)), (0, (2, 1))), ((0, (1, 1)), (0, (2, 2)))

function outer(now, (x, y))
    fan = 3 / 4 * now.d[2] * [sign(x - 1) * (1 - y), 1 - abs(x - 1)]
    flux = now.walls == PLATES ? fan : now.d
    return now.ε \ (flux - now.b * [y, x]) - now.c * [y, x] - [now.γ, 0]
end
field(now, s, (x, y)) = outer(now, (x, y)) - now.ε \ (now.g * s * [y, x])
voltage(now, (x, y)) = now.c * x * y + now.γ * x

# Integral of E δ E' over the box. Gauss's rule with two points per cell is exact. The fields
# of the charges and of the walls are orthogonal.
function pairing(now, next, δ, s)
    points = [i + 1 / 2 + t for i = 0:1 for t in (-1, 1) ./ sqrt(12)]
    walls = sum(outer(now, (x, y))' * δ * outer(next, (x, y)) for x in points, y in points) / 4
    return s == 0 ? walls : walls + δ * now.g * s^2 / (now.ε * next.ε)
end
energy(now, s) = pairing(now, now, now.ε, s) / 2
# Work of the material and of the walls while the particles rest.
function works(now, next, s)
    material = -pairing(now, next, next.ε - now.ε, s) / 2
    return [material, energy(next, s) - energy(now, s) - material]
end

function pair(now)
    species = [ParticleSet{2,Float64}(1; q = 1, m = 2), ParticleSet{2,Float64}(1; q = -2, m = 4)]
    starts = (4, 0.25, 0.3, 0.4, -0.3), (1 / 2, 0.3, 0.2, -0.5, 0.2)
    for (ps, (w, start...)) in zip(species, starts)
        foreach((a, value) -> a[1] = value, (ps.x..., ps.v[1:2]...), start)
        ps.weight[1] = now.walls == GROUNDED ? w : 0
    end
    return species
end
function corners(now)
    now.walls == PLATES && return (0.0, 2now.γ, 0.0, 2now.γ)
    return now.c == 0 ? nothing : (0.0, 0.0, 0.0, 4now.c)
end
function flux(now)
    b, (d, e) = 2now.b, now.d
    return ((-d, b - d), (d, d - b)), ((-e, b - e), (e, e - b))
end
box(now, split = COARSE) =
    CartesianAMRHierarchy((2, 2), (2.0, 2.0), split; neumann = now.walls .== :insulated)
# A program gives c for the steps at which the voltage changes.
function model(now, program = Dict())
    steps = sort!(collect(keys(program)))
    profiles = [(0.0, 0.0, 0.0, 4program[n]) for n in steps]
    electrodes = if isempty(program)
        slope = now.walls == GROUNDED ? now.γ : 0.0
        (; electrode_corners = corners(now), electrode_gradient = (slope, 0.0))
    else
        (; electrode_program = (; steps, corners = profiles))
    end
    options = (; rtol = 1e-13, neumann_flux = flux(now), permittivity = now.ε, electrodes...)
    clouds, species = YeeTriangularCloud.((1 / 16, 1 / 8)), pair(now)
    st = AdaptiveCompositeElectrostaticPIC(box(now), species; clouds, options...)
    return init!(st, species), species
end
function change!(st, species, next, names)
    names == (:ε,) && return set_dielectric_permittivity!(st, species, next.ε)
    names == (:c,) && return set_electrode_corners!(st, species, corners(next))
    names in ((:d,), (:b,)) && return set_neumann_flux!(st, species, flux(next))
    profiles = flux(next), corners(next)
    return set_electrostatic_boundary_profiles!(st, species, profiles...; permittivity = next.ε)
end

near(a, b) = all(<(1e-11), abs.(a .- b))
pick(x, name, default) = isdefined(x, name) ? getfield(x, name) : default
const CHANGES = (
    :electrode_transition,
    :material_transition,
    :profile_transition,
    :boundary_transition,
    :neumann_transition,
)
const WORKS = (:material_work, :electrode_work, :neumann_work, :residual_work)
# What an archive says about the walls, for some file formats.
const TEXTS = Dict(
    7 => "fixed outward Neumann displacement",
    11 => "after completed-state changes",
    12 => "voltages after a completed-state change",
    13 => "electrode and Neumann profiles after",
    15 => "completed-state dielectric changes",
    16 => "dielectric, electrode and Neumann profiles after",
    19 => "grounded Cartesian composite box",
    22 => "electrode voltage program",
)

# Check the model against the exact motion after each operation: a step, another mesh or other
# profiles. A number is the format of a file with the state. There, also check the energies and
# works, and go on with a restarted model. Return the saved states with their models.
function follow(start, operations...; program = Dict())
    now, h, saved = merge(START, start), 1 / 16, []
    st, species = model(now, program)
    X, V, rates = [[0.25, 0.3], [0.3, 0.2]], [[0.4, -0.3], [-0.5, 0.2]], [1 / 2, -1 / 2]
    Q = now.walls == GROUNDED ? [4, -1] : [0, 0]
    moment() = sum(Q .* prod.(X))
    outside() = sum(Q .* voltage.(Ref(now), X))
    function kick!()
        s = moment()
        foreach((v, x, rate) -> v .+= h / 2 * rate * field(now, s, x), V, X, rates)
    end
    steps, changes, last, path, mesh, exchange = 0, 0, 0.0, 0.0, 0.0, zeros(4)
    for operation in operations
        next = now
        if operation == :step
            last = outside()
            kick!()
            foreach((x, v) -> x .+= h * v, X, V)
            kick!()
            last -= outside()
            path, steps = path + last, steps + 1
            step!(st, species, h)
            next = merge(now, (; c = get(program, steps, now.c)))
        elseif operation isa Symbol
            next = merge(now, (; g = operation == :split ? 51 / 8 : 3 / 8))
            mesh += energy(next, moment()) - energy(now, moment())
            unsplit = now.walls == PLATES ? () : COARSE
            regrid!(st, species, box(now, operation == :split ? FINE : unsplit))
        elseif operation isa NamedTuple
            next = merge(now, operation)
            for _ = 1:2 # The second call finds nothing to change.
                change!(st, species, next, keys(operation))
            end
        end
        if operation isa NamedTuple || next.c != now.c
            free = (; c = 0.0, γ = 0.0)
            (material, walls), (_, insulated) =
                works(now, next, moment()), works(merge(now, free), merge(next, free), 0)
            exchange += [material, walls - insulated, insulated, 0]
            changes += 1
        end
        now = next

        @test (st.step, st.time) == (steps, steps * h)
        @test near([ps.x[d][1] for ps in species, d = 1:2], stack(X; dims = 1))
        @test near([ps.v[d][1] for ps in species, d = 1:2], stack(V; dims = 1))
        point = (0.1, 0.4)
        @test near(composite_electric_field(st, point), [field(now, moment(), point); 0])
        @test near(st.mesh_work, mesh)
        operation isa Int || continue

        record, twin = H._checkpoint_state(st, species), model(now, program)
        @test record.schema_version == operation
        @test occursin(get(TEXTS, operation, ""), H._ace_boundary_description(st))
        push!(saved, (; record, run = (st, species)))
        H._restore_checkpoint_state!(twin..., record)
        @test isempty(differences(contents(H._checkpoint_state(twin...)), contents(record)))
        st, species = twin
        result = composite_electrostatic_diagnostics(st, species)
        @test result.accounting_defect == 0 && near(result.field_energy, energy(now, moment()))
        ledger = pick(result, :electrode, (; last_work = 0, cumulative_work = 0))
        @test near(ledger.last_work, last) && near(ledger.cumulative_work, path)
        found = 0
        for name in CHANGES
            isdefined(result, name) || continue
            change = getfield(result, name)
            totals = pick(change, :cumulative, change)
            for (work, value) in zip(WORKS, exchange)
                @test near(pick(totals, work, 0), value)
            end
            @test pick(change, :count, 1) == changes
            found += 1
        end
        @test found == (changes > 0)
        isdefined(result, :dielectric) || continue
        displaced = result.dielectric
        if now.walls == GROUNDED
            ε, outward = Rational(now.ε), displaced.outward_boundary_displacement_flux
            jumps = displaced.interior_normal_displacement_jumps
            @test outward == ε * result.outward_boundary_flux
            @test jumps == ε * result.interior_normal_flux_jumps
            @test near(result.physical_flux_reaction_defect, sum(outward) - sum(Q))
        else
            outward = displaced.neumann_outward_displacement_flux
            @test near(outward, result.neumann.prescribed_face_flux)
        end
    end
    return saved
end

# Put another value at one place of a saved state. Names and vector indices lead to it.
function put(new, path...)
    isempty(path) && return old -> new isa Function ? new(old) : new
    key, inner = path[1], put(new, path[2:end]...)
    return function (x)
        if x isa Vector
            y = copy(x)
            y[key] = inner(x[key])
            return y
        end
        names, fields = fieldnames(typeof(x)), []
        for name in names
            push!(fields, name == key ? inner(getfield(x, name)) : getfield(x, name))
        end
        return x isa NamedTuple ? NamedTuple{names}(Tuple(fields)) : typeof(x)(fields...)
    end
end
raise(x) = x + 1
# Add amounts to several values at one place. A sum or difference of them can stay the same.
shift(path...; amounts...) =
    foldl(∘, [put(x -> x + amount, path..., name) for (name, amount) in amounts])
# Loading a damaged state must fail and leave the model as it was. Each row holds the message,
# the new value or a function of the old one, and the path to it.
function refuse((; record, run), rows...)
    for (message, new, path...) in rows
        damaged = put(new, path...)(record)
        check_rejected(() -> H._restore_checkpoint_state!(run..., damaged), message, run...)
    end
end
const INFINITE = big(1) // big(0)
const RECEIPT, WITNESS, SERIES = :last_regrid_report, :regrid_witness, :neumann_series
const PROFILE, MATERIAL = :profile_series, :material_series
const VOLTAGE, DIELECTRIC = :electrode_transition, :material_transition
const STEP = (:current, :last_step_report)
# These three changes keep the balance of the energy.
trade(series) = shift(series, :latest, :report; electrode_work = 1, residual_work = -1)
const REMESHED = shift(; mesh_work = 1, physical_defect = -1, field_defect = -1)
const SEEDED = shift(; initial_energy = 1, physical_defect = -1, field_defect = -1)

@testset "A voltage appears, changes and vanishes between regrids" begin
    changes = :split, 19, (; c = 0.5), :step, (; c = -0.25), 18, :join, (; c = 0.0), :step, 18
    remeshed, changed, removed = follow((;), :step, changes...)
    refuse(
        remeshed,
        ("checkpoint family/schema/phase", 1, :schema_version),
        ("physical payload layout differs", x -> x[1:1], :current, :species),
        ("particle component sizes differ", empty, :current, :species, 1, :weight),
        ("refinement order is not canonical", reverse, :current, :refinements),
        ("saved potential is invalid", NaN, :current, :phi, 1),
        ("phase types or bounds differ", -1, :regrid_count),
        ("must retain positive duration", 0.0, :last_dt),
        ("epoch origin is inconsistent", 0, :epoch_start_step),
        ("remesh witness has an incompatible phase", 0, :regrid_count),
        ("cumulative energy ledger differs", raise, :initial_energy),
        ("has stale prior history", put(0, :epoch_start_step) ∘ put(0.0, :epoch_start_time)),
        ("lost its preceding physical payload", nothing, :history),
        ("retained history epoch/global clock differs", 1, :history, :epoch_start_step),
        ("retained ending particles differ", raise, :history, :state, :species, 1, :id, 1),
        ("profiles differ from their static phase", 1, WITNESS, :transition_count),
        ("witness differs from its receipt", NaN, WITNESS, :after_phi, 1),
        ("endpoint differs from the current state", x -> 2x, WITNESS, :after_phi, 1),
        ("regrid receipt chronology differs", raise, RECEIPT, :regrid),
        ("regrid receipt has the wrong epoch", 0, RECEIPT, :step),
        ("regrid topology receipt differs", raise, RECEIPT, :before_leaves),
        ("mesh-work receipt differs", raise, RECEIPT, :mesh_work),
        ("inventory identities differ", raise, RECEIPT, :after_inventory, :inside),
        (
            "changed physical source inventory",
            shift(RECEIPT, :after_inventory; background = 1, free_conductor = -1, net_wall = -1),
        ),
        ("ending receipt differs", shift(RECEIPT; kinetic_before = 1, kinetic_after = 1)),
        ("differs from its signed mesh ledger", REMESHED),
    )
    # Two other split cells side by side have one more free vertex.
    beside = ((0, (1, 1)), (0, (1, 2)))
    marker(count) = (; count, fallback_after = false)
    refuse(
        changed,
        ("first corner transition differs", marker(3), PROFILE, :first_corner_transition),
        ("differs from the first crossing", marker(2), PROFILE, :first_corner_transition),
        ("series chronology differs", 0.1, PROFILE, :latest, :time),
        ("an invalid profile count", 9, :history, :transition_count),
        ("preceding boundary profile", (0.0, 0.0, 0.0, 9.0), :history, :electrode_corners),
        ("precedes another mesh or clock", 9, RECEIPT, :step),
        ("regrid differs from the fixed clock", 1 / 32, RECEIPT, :time),
        ("regrid work differs", shift(RECEIPT; kinetic_before = 1, kinetic_after = 1)),
        (
            "historical regrid source topology differs",
            put(beside, RECEIPT, :before_refinements) ∘ put(4, RECEIPT, :before_dofs),
        ),
        ("its original solve", raise, PROFILE, :latest, :before, :last_solve_report, :iterations),
        ("exchange differs from its replay", trade(PROFILE)),
        ("latest material field differs", raise, :current, :last_solve_report, :iterations),
        ("changed particle values", raise, PROFILE, :latest, :before, :species, 1, :id, 1),
    )
    refuse(
        removed,
        ("series epoch differs", put(3, :epoch_start_step) ∘ put(3 / 16, :epoch_start_time)),
        ("its boundary epoch", (0.0, 0.0, 0.0, 9.0), PROFILE, :regrid, :corners),
        ("transition differs from the fixed clock", 1 / 32, PROFILE, :latest, :last_dt),
        ("next boundary transition differ", raise, PROFILE, :regrid, :before, :species, 1, :id, 1),
    )
end

@testset "Voltages change before and after a regrid" begin
    changes = (; c = 0.5), 12, (; c = 0.125), :split, 13, :step
    isolated, repeated = follow((; c = 0.25), :step, :step, changes...)
    before = (VOLTAGE, :before, :state)
    refuse(
        isolated,
        ("voltage transition lacks corner profiles", nothing, VOLTAGE, :before_corners),
        ("voltage ending field layout differs", nothing, VOLTAGE, :after_phi),
        ("transition work must be finite", INFINITE, VOLTAGE, :report, :neumann_work),
        ("voltage profile is invalid", (0.0, 0.0, 0.0, 2.0), VOLTAGE, :before_corners),
        ("transition clock layout differs", 1, VOLTAGE, :before, :epoch_start_step),
        ("clock differs from fixed replay", 1 / 8, VOLTAGE, :before, :last_dt),
        # The rounded sum with the duration is still the time after the step.
        ("step starts off clock", prevfloat, before..., :last_step_report, :time_before),
        ("ending potential is invalid", NaN, VOLTAGE, :after_phi, 1),
        ("transition work differs", raise, VOLTAGE, :report, :residual_work),
        ("changed the particle state", raise, before..., :species, 1, :id, 1),
        ("chronology differs", put(0, :epoch_start_step) ∘ put(0.0, :epoch_start_time)),
        ("has mesh accounting/origin", REMESHED),
        ("saved electrode work must be finite", INFINITE, :current, :last_electrode_work),
        ("electrode energy or last work differs", raise, :current, :last_electrode_work),
        (
            "electrode work differs from the stored path",
            shift(before...; last_electrode_work = 1) ∘
            shift(before..., :last_step_report; trajectory_defect = -1, total_defect = -1),
        ),
    )
    # The state before the last change becomes the state after it.
    function unchanged(s)
        latest, start = s.neumann_series.latest, (SERIES, :latest, :before)
        voltages = put(latest.after_corners, SERIES, :latest, :before_corners)
        report = put(latest.after_solve_report, start..., :last_solve_report)
        return (voltages ∘ report ∘ put(copy(latest.after_phi), start..., :phi))(s)
    end
    refuse(
        repeated,
        ("work prefix must be finite", INFINITE, SERIES, :prefix, :residual_work),
        ("count or work prefix differs", 0, SERIES, :count),
        ("series work receipt differs", INFINITE, SERIES, :latest, :report, :residual_work),
        ("regrid profile count differs", 9, SERIES, :regrid, :transition_count),
        ("Neumann profile type differs", 1, SERIES, :latest, :before_flux),
        ("field witness has an invalid layout", nothing, SERIES, :latest, :after_phi),
        ("requires active corner voltages", nothing, :history, :electrode_corners),
        ("historical profile layout differs", x -> x[keys(x)[1:6]], :history),
        ("lost its regrid receipt", 0, :regrid_count),
        ("lost its Neumann series epoch", 1, SERIES, :regrid, :transition_count),
        ("noncanonical corners", (-0.0, 0.0, 0.0, 2.0), SERIES, :latest, :before_corners),
        ("historical ending potential is invalid", NaN, SERIES, :latest, :after_phi, 1),
        ("series work differs from replay", trade(SERIES)),
        ("replay changed particle state", raise, SERIES, :latest, :before, :species, 1, :id, 1),
        ("and next regrid differ", raise, SERIES, :regrid, :before, :species, 1, :id, 1),
        ("changed its ending field", raise, SERIES, :regrid, :after_solve_report, :iterations),
        ("boundary witness has no profile change", unchanged),
    )
end

@testset "A program changes the voltage after given steps" begin
    program = Dict(0 => 0.25, 1 => 0.5, 3 => -0.25)
    programmed = only(follow((; c = 0.25), :split, :step, :step, :step, 22, :step; program))
    later = (0.0, 0.0, 0.0, 2.0)
    report = (:history, :state, :last_step_report)
    refuse(
        programmed,
        ("program checkpoint phase differs", -1, :step),
        ("transition differs from its program", 3, SERIES, :count),
        ("drift uses the wrong electrode knot", 0, :history, :transition_count),
        (
            "remesh uses the wrong electrode knot",
            put(1, SERIES, :regrid, :transition_count) ∘ put(later, SERIES, :regrid, :corners),
        ),
        ("step start differs from the fixed clock", prevfloat, report..., :time_before),
        (
            "retained epoch start differs",
            put(nextfloat, :history, :epoch_start_time) ∘
            put(nextfloat, report..., :epoch_start_time),
        ),
        ("first remesh differs from its seed energy", SEEDED),
    )
    st, species = programmed.run
    operation = () -> set_electrode_corners!(st, species, later)
    check_rejected(operation, "program fixes its boundary and material", st, species)
end

@testset "The material changes at fixed and at changing voltages" begin
    changes = (; ε = 3.0), 14, :split, :step, (; ε = 2.5), 15, (; c = 0.5, ε = 2.0), :step, 16
    static, isolated, repeated, joint = follow((; c = 0.25, ε = 2.0), :step, 5, changes...)
    event = H._AdaptiveCompositeCrossing{2}(1, 1, 1 // 2, 1, 1, (true, false))
    prior = (:current, :prior_electrode_phi)
    refuse(
        static,
        ("aliases live/private/geometry", first(static.run).phi, :current, :phi),
        ("noncanonical or unsupported fields", s -> (; s..., extra = 1)),
        ("require canonical Int tuples", (((0, 1), (1, 2)),), :current, :refinements),
        ("exact-type vectors/scalars", x -> [merge(p, (; q = 1)) for p in x], :current, :species),
        ("saved solve receipt type differs", nothing, :current, :last_solve_report),
        ("saved step receipt type differs", 1, STEP...),
        ("saved prior work field type differs", 1, prior...),
        ("saved transport type differs", 1, :current, :transport),
        ("prior work field is invalid", NaN, prior..., 1),
        ("fails original Gauss", x -> 2x, prior..., 1),
        ("last step chronology differs", raise, STEP..., :step_after),
        ("last step interval is invalid", 1e-9, STEP..., :time_before),
        ("step exact scalars are invalid", INFINITE, STEP..., :kick_work),
        ("step work identities differ", raise, STEP..., :kick_work),
        ("its ending physical state", shift(STEP...; kinetic_before = 1, kinetic_after = 1)),
        ("crossing receipt is invalid", x -> [x; event], STEP..., :crossings),
        (
            "step work differs from its original rows",
            shift(STEP...; field_before = 1, source_work = 1) ∘
            shift(STEP...; trajectory_defect = -1, total_defect = -1),
        ),
        ("electrode voltage energy is invalid", raise, :electrode_regrid_offset),
        (
            "electrode work differs from the voltage ledger",
            shift(; initial_electrode_voltage_energy = 1, initial_energy = -1),
        ),
    )
    refuse(
        isolated,
        ("material layout differs", nothing, DIELECTRIC, :after_phi),
        ("transition work must be finite", INFINITE, DIELECTRIC, :report, :cross),
        ("requires one fixed hierarchy", 1, :regrid_count),
        ("dielectric material is noncanonical", ε -> ε .+ 1, DIELECTRIC, :before_permittivity),
        ("ending dielectric field differs", x -> 2x, DIELECTRIC, :after_phi, 1),
        ("transition work differs", raise, DIELECTRIC, :report, :cross),
        ("differs from its transition", raise, DIELECTRIC, :before, :state, :species, 1, :id, 1),
    )
    refuse(
        repeated,
        ("count or work prefix differs", 0, MATERIAL, :count),
        ("history electrode prefix differs", raise, MATERIAL, :prefix, :electrode_work),
        ("history work receipt differs", INFINITE, MATERIAL, :latest, :report, :cross),
        ("regrid material epoch differs", 0, MATERIAL, :regrid, :transition_count),
        ("different active profiles", reverse, MATERIAL, :latest, :after_material),
        ("material differs from its epoch", reverse, MATERIAL, :regrid, :material),
    )
    label(kind, version) = put(kind, :integrator) ∘ put(version, :schema_version)
    crossed = label(:vacuum_dielectric_profile_series_adaptive_composite_es, 17)
    refuse(
        joint,
        ("vacuum history differs from its schema", crossed),
        ("corner history differs", label(:corner_profile_series_adaptive_composite_es, 18)),
        ("material regions are noncanonical", reverse, PROFILE, :regrid, :material),
        ("material region layout differs", empty, PROFILE, :regrid, :material),
    )
end

@testset "A dielectric fills the box and leaves it" begin
    changes = (; ε = 2.0), :step, 17, :split, (; ε = 1.0), (; c = 0.0), :step, 18
    filled, _ = follow((; c = 0.25), changes...)
    marker(count, vacuum_after) = (; count, vacuum_after)
    refuse(
        filled,
        ("vacuum transition differs", marker(2, false), PROFILE, :first_vacuum_transition),
        ("the first crossing", marker(1, true), PROFILE, :first_vacuum_transition),
        ("material history seed energy differs", SEEDED),
    )
end

@testset "The flux through insulated walls changes" begin
    changes = (; b = 0.0), 11, :step, :join, 11, (; d = [0.5, -0.25]), :step
    start = (; walls = INSULATED, b = 0.5, d = [0.25, 0.5])
    static, changed, remeshed = follow(start, :step, 7, :split, changes...)
    refuse(
        static,
        ("background density requires original Q", 0.0, :current, :background_density),
        ("bound background density differs", raise, :current, :background_density),
    )
    refuse(
        changed,
        ("legacy regrid evidence differs", 1, SERIES, :regrid, :transition_count),
        ("old regrid endpoint differs", shift(RECEIPT; kinetic_before = 1, kinetic_after = 1)),
    )
    each(f, flux) = map(pair -> map(f, pair), flux)
    even(flux) = each(face -> zero.(face), flux)
    refuse(
        remeshed,
        ("wrong active boundary profile", x -> each(raise, x), :history, :neumann_flux),
        ("Neumann profile is noncanonical", even, SERIES, :latest, :before_flux),
        ("series differs from the fixed clock", 1 / 32, SERIES, :latest, :last_dt),
        ("replay changed particle state", raise, SERIES, :regrid, :before, :species, 1, :id, 1),
        ("inventory schema/closure differs", raise, RECEIPT, :after_inventory, :particle),
        ("has a step/time change", 3 / 32, :epoch_start_time),
    )
    # The total flux belongs to the charge in the box, which stays.
    st, species = static.run
    more = ((1, 1), (0, 0))
    operation = () -> set_neumann_flux!(st, species, more)
    check_rejected(operation, "changed total outward displacement", st, species)
    both = () -> set_electrostatic_boundary_profiles!(st, species, more, nothing; permittivity = 2)
    check_rejected(both, "must preserve total outward displacement", st, species)
end

@testset "A material with principal directions turns the field" begin
    start = (; walls = INSULATED, d = [0.25, 0.5])
    changes = (; ε = [3.0 -1; -1 2]), (; d = [0.5, -0.25]), :split, 16, :step
    _, joint = follow((; start..., ε = [2.0 1; 1 3]), 9, :step, changes...)
    ramp = (0.0, 0.0, 0.0, 1.0)
    refuse(
        joint,
        ("inconsistent electrode ownership", ramp, PROFILE, :latest, :before_corners),
        ("material region layout differs", nothing, PROFILE, :latest, :before_material),
    )
    changes = 8, (; ε = [1.0 0; 0 3]), 14, :step
    _, initial = follow((; start..., ε = [2.0 0; 0 0.5]), changes...)
    refuse(
        initial,
        ("transition has physical history", 1.0, DIELECTRIC, :before, :last_dt),
        ("transition seed energy differs", raise, :initial_energy),
        ("clock must be zero", 1.0, :last_dt),
        ("physical history is not empty", REMESHED),
    )
end

@testset "Voltage and flux change together between two plates" begin
    changes = (; γ = -0.125, d = [0.0, 0.5]), 13, :step, (; d = [0.0, -0.25]), :step
    joint = only(follow((; walls = PLATES, γ = 0.25), :step, :join, changes...))
    strata = (RECEIPT, :after_inventory, :strata)
    refuse(
        joint,
        ("inventory schema differs", x -> x[1:8], strata...),
        ("axis has wall-tail charge", x -> (x[1] + 1, x[2] - 1, x[3:9]...), strata...),
    )
end

@testset "A change that the history cannot repeat is refused" begin
    ramp = merge(START, (; γ = 0.5, ε = 2.0))
    st, species = model(ramp)
    regrid!(st, species, box(ramp, FINE))
    for (message, operation) in (
        "requires a grounded fallback" =>
            () -> set_electrode_corners!(st, species, (0.0, 0.0, 0.0, 1.0)),
        "material history requires the original remesh" =>
            () -> set_dielectric_permittivity!(st, species, 3),
        "profile history requires the original remesh" =>
            () -> set_dielectric_permittivity!(st, species, 1),
    )
        check_rejected(operation, message, st, species)
    end
end
