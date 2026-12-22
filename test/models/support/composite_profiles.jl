# Two charges in a box while the mesh, the voltages, the flux through insulated walls and the
# material change between the steps. The motion is known exactly.
include("saved_states.jl")

const GROUNDED, INSULATED = (:grounded, :grounded), (:insulated, :insulated)
const PLATES = (:grounded, :insulated)

# All particles stay in the quarter [0, 1/2]² of the box [0, 2]² with 2×2 cells. The voltages of
# grounded walls give the potential c x y, and the flux through insulated walls gives the
# displacement d - b (y, x). Only the grounded box holds charges. With s = Σ Q x y, they add
# g s x y / ε. On four cells, the only free vertex has the stiffness 8/3, so that g = 3/8. This
# remains if two opposite cells without charges are split, because x y is harmonic. If the cell
# at the origin is split, its center and the center of the box have the stiffness
# [8/3 -2/3; -2/3 17/6], and g is 16 times the first element of the inverse, which is 51/8.
const START =
    (; walls = GROUNDED, c = 0.0, γ = 0.0, b = 0.0, d = [0.0, 0.0], ε = 1.0, fine = false)
const COARSE, FINE = ((0, (1, 2)), (0, (2, 1))), ((0, (1, 1)), (0, (2, 2)))
strength(now) = now.fine ? 51 / 8 : 3 / 8

# Between two plates, the voltages give γ x and the flux d₂ through the other sides gives
# d₂ x (β + α y) near the origin. By symmetry, three vertices have unknown potentials. For a unit
# flux, they are 168/239, 144/239 and 99/478 at (1, 0), (3/2, 0) and (3/2, 1/2) on the coarse
# mesh. The fine mesh is its mirror image, so that the energy 198/239 d₂² is the same.
function outer(now, (x, y))
    now.walls == INSULATED && return now.ε \ (now.d - now.b * [y, x])
    β, α = now.fine ? (288, -378) ./ 239 : (168, -168) ./ 239
    return -now.c * [y, x] - [now.γ, 0] - now.d[2] * [β + α * y, α * x]
end
field(now, s, (x, y)) = outer(now, (x, y)) - now.ε \ (strength(now) * s * [y, x])

# Integral of E δ E' over the box. Gauss's rule with two points per cell is exact. The fields
# of the charges and of the walls are orthogonal.
function pairing(now, next, δ, s)
    points = [i + 1 / 2 + t for i = 0:1 for t in (-1, 1) ./ sqrt(12)]
    walls = sum(outer(now, (x, y))' * δ * outer(next, (x, y)) for x in points, y in points) / 4
    return s == 0 ? walls : walls + δ * strength(now) * s^2 / (now.ε * next.ε)
end
plates(now) = [0, 2now.γ^2, 198 / 239 * now.d[2]^2]
energy(now, s) = now.walls == PLATES ? sum(plates(now)) : pairing(now, now, now.ε, s) / 2
# Works of the material, the voltages and the flux while the particles rest.
function works(now, next, s)
    now.walls == PLATES && return plates(next) - plates(now)
    material = -pairing(now, next, next.ε - now.ε, s) / 2
    walls = energy(next, s) - energy(now, s) - material
    return now.walls == GROUNDED ? [material, walls, 0] : [material, 0, walls]
end

function pair(now)
    species = [ParticleSet{2,Float64}(1; q, m) for (q, m) in ((0.7, 1.4), (-0.3, 0.6))]
    starts = (5.9, 0.25, 0.3, 0.4, -0.3), (3.1, 0.3, 0.2, -0.5, 0.2)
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
    electrodes = if isempty(program)
        # Without voltages at the corners, a gradient gives the potential γ x.
        slope = now.walls == PLATES ? 0.0 : now.γ
        (; electrode_corners = corners(now), electrode_gradient = (slope, 0.0))
    else
        profiles = [corners(merge(now, (; c = program[n]))) for n in steps]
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
# The report shows no complete records of these changes.
const RECORDS = (:neumann_series, :material_series, :profile_series, :regrid_witness)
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

# A face with equal ends holds one number, and walls without any flux hold nothing.
ends(::Nothing) = ((0, 0), (0, 0)), ((0, 0), (0, 0))
ends(flux) = map(axis -> map(face -> face isa Tuple ? face : (face, face), axis), flux)
# Check the walls and the material in a report, which can omit some of them.
function check_report(report, now, prefix = "")
    value(name, default) = pick(report, Symbol(prefix, name), default)
    @test value(:corners, corners(now)) == corners(now)
    @test ends(value(:flux, flux(now))) == flux(now)
    entry = now.ε == 1 ? [] : [H._acq_material_entry(now.ε, Val(2))]
    cells = something(value(:material, value(:permittivity, entry)), [])
    @test unique(x isa Pair ? last(x) : x for x in cells) == entry
end

# Check the model against the exact motion after each operation: a step, another mesh or other
# profiles. A number is the format of a file with the state. There and at the end, also check
# the energies and works. Go on with a model that starts from the saved state, and return these
# states with their models.
function follow(start, operations...; program = Dict())
    now, h, saved = merge(START, start), 1 / 16, []
    st, species = model(now, program)
    X, V, rates = [[0.25, 0.3], [0.3, 0.2]], [[0.4, -0.3], [-0.5, 0.2]], [1 / 2, -1 / 2]
    Q = now.walls == GROUNDED ? [0.7 * 5.9, -0.3 * 3.1] : [0, 0]
    moment() = sum(Q .* prod.(X))
    outside() = now.c * moment()
    function kick!()
        s = moment()
        foreach((v, x, rate) -> v .+= h / 2 * rate * field(now, s, x), V, X, rates)
    end
    steps, changes, last, path, mesh, exchange = 0, 0, 0.0, 0.0, 0.0, zeros(3)
    epoch, latest, remeshed = 0, nothing, nothing
    for operation in (operations..., :end)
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
        elseif operation in (:split, :join)
            next = merge(now, (; fine = operation == :split))
            mesh += energy(next, moment()) - energy(now, moment())
            regrid!(st, species, box(now, operation == :split ? FINE : COARSE))
            epoch, remeshed = steps, (now, changes)
        elseif operation isa NamedTuple
            next = merge(now, operation)
            for _ = 1:2 # The second call finds nothing to change.
                change!(st, species, next, keys(operation))
            end
        end
        if operation isa NamedTuple || next.c != now.c
            exchange += works(now, next, moment())
            changes += 1
            epoch, latest = steps, (now, next, steps)
        end
        now = next

        @test (st.step, st.time) == (steps, steps * h)
        @test near([ps.x[d][1] for ps in species, d = 1:2], stack(X; dims = 1))
        @test near([ps.v[d][1] for ps in species, d = 1:2], stack(V; dims = 1))
        point = (0.1, 0.4)
        @test near(composite_electric_field(st, point), [field(now, moment(), point); 0])
        @test near(st.mesh_work, mesh)
        operation isa Int || operation == :end || continue

        result = composite_electrostatic_diagnostics(st, species)
        @test isempty(intersect(keys(result), RECORDS))
        @test result.accounting_defect == 0 && near(result.field_energy, energy(now, moment()))
        @test result.epoch_steps == steps - epoch
        ledger = pick(result, :electrode, (; last_work = 0, cumulative_work = 0))
        @test near(ledger.last_work, last) && near(ledger.cumulative_work, path)
        # The voltages times the charges of the particles and times those that they induce.
        voltage = outside()
        induced = pairing(now, now, now.ε, 0) - voltage
        @test near(pick(ledger, :voltage_energy, voltage), voltage)
        @test near(pick(ledger, :weighted_reaction_pairing, induced), induced)
        @test near(pick(ledger, :regrid_reaction_change, 0), 0)
        found = 0
        for name in CHANGES
            isdefined(result, name) || continue
            change = getfield(result, name)
            totals = pick(change, :cumulative, change)
            for (work, value) in zip(WORKS, [exchange; 0])
                @test near(pick(totals, work, 0), value)
            end
            @test pick(change, :count, 1) == changes
            before, after, step = latest
            @test (change.step, change.time) == (step, step * h)
            check_report(change, before, :before_)
            check_report(change, after, :after_)
            if remeshed !== nothing && isdefined(change, :cumulative)
                material = pick(change, :last_regrid_material, nothing)
                regrid = pick(change, :last_regrid_profile, material)
                @test regrid.transition_count == remeshed[2]
                check_report(regrid, remeshed[1])
            end
            found += 1
        end
        @test found == (changes > 0)
        if isdefined(result, :dielectric) && now.walls == GROUNDED
            ε, displaced = Rational(now.ε), result.dielectric
            outward = displaced.outward_boundary_displacement_flux
            jumps = displaced.interior_normal_displacement_jumps
            @test outward == ε * result.outward_boundary_flux
            @test jumps == ε * result.interior_normal_flux_jumps
            @test near(result.physical_flux_reaction_defect, sum(outward) - sum(Q))
        elseif isdefined(result, :dielectric)
            outward = result.dielectric.neumann_outward_displacement_flux
            @test near(outward, result.neumann.prescribed_face_flux)
        end
        if operation == :end
            # A state that has moved on can be saved again. A new format would take seconds to
            # compile.
            known = [record.schema_version for (record, _) in saved]
            if H._ace_checkpoint_version(st) in known
                @test H._checkpoint_state(st, species).step == steps
            end
            break
        end

        record, twin = H._checkpoint_state(st, species), model(now, program)
        @test (record.schema_version, record.integrator) == (operation, kind(operation))
        @test occursin(get(TEXTS, operation, ""), H._ace_boundary_description(st))
        H._restore_checkpoint_state!(twin..., record)
        @test isempty(differences(contents(twin...), contents(st, species)))
        push!(saved, Any[record, (st, species)])
        st, species = twin
    end
    return saved
end

# Loading a damaged state must fail and leave the model as it was. Each row holds the message
# and the damage.
function refuse((record, run), rows...)
    before = contents(run...)
    for (message, damage) in rows
        damaged = damage(record)
        @test_throws message H._restore_checkpoint_state!(run..., damaged)
    end
    @test isempty(differences(contents(run...), before))
end

# A record inside of a saved state, and its parts, must have the known fields and types. Loading a
# state of another type takes seconds to compile, so call the function of the loader that reads
# this record.
function check_record(arrays, (state, (st, _)), name, parts, rows...)
    record, extend = getfield(state, name), x -> (; x..., extra = 1)
    @test_throws "valid checkpoint container" arrays(1, st)
    for path in ((), parts...)
        @test_throws "noncanonical or unsupported fields" arrays(put(extend, path...)(record), st)
    end
    for (message, damage) in rows
        @test_throws message arrays(damage(record), st)
    end
end

const INFINITE = big(1) // big(0)
const RECEIPT, STEP = :last_regrid_report, (:current, :last_step_report)
# These changes keep the balance of the energy.
trade(place...) =
    put(raise, place..., :report, :electrode_work) ∘ put(lower, place..., :report, :residual_work)
const WARMER = put(raise, RECEIPT, :kinetic_before) ∘ put(raise, RECEIPT, :kinetic_after)
const REMESHED = put(raise, :mesh_work) ∘ put(lower, :physical_defect) ∘ put(lower, :field_defect)
const SEEDED =
    put(raise, :initial_energy) ∘ put(lower, :physical_defect) ∘ put(lower, :field_defect)
# The name and the version of another file format.
label(version) = put(kind(version), :integrator) ∘ put(version, :schema_version)
