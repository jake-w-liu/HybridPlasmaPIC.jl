# Electrostatic particles between two isolated plates, on a mesh that changes between steps.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/saved_states.jl")

const COARSE = StaticAMRHierarchy1D(4, 8.0, ())
const FINE = StaticAMRHierarchy1D(4, 8.0, ((1, 2, 2),))

# One unit ion with a cloud that is narrower than each cell. By Gauss's law, the field is
# -1/2 + x/8 plus the charge left of x. A cell has its mean, in which the ion counts with the
# part of the cell behind it.
function ion(x = 5 / 2, v = 5 / 4)
    ps = ParticleSet{1,Float64}(1)
    ps.x[1][1], ps.v[1][1] = x, v
    return [ps]
end
build(species = ion()) = DynamicCompositeElectrostaticPIC(
    COARSE,
    species;
    shape = YeeTriangularCloud(1 / 8),
    background_charge = 1 / 8,
    left_plate_charge = -1 / 2,
)
model(species = ion()) = (init!(build(species), species), species)
function field(mesh, x)
    upper = mesh.vertices[2:end]
    return -1 // 2 .+ (upper .- mesh.widths ./ 2) ./ 8 .+ clamp.((upper .- x) ./ mesh.widths, 0, 1)
end
stored(mesh, x) = sum(mesh.widths .* field(mesh, x) .^ 2) / 2
function advance(mesh, x, v, h)
    force(x) = field(mesh, x)[searchsortedlast(mesh.vertices, x)]
    half = v + h / 2 * force(x)
    moved = x + h * half
    return moved, half + h / 2 * force(moved)
end

@testset "A new mesh leaves the ion in place and books the change of the field energy" begin
    # The ion passes the node at 3 in the second step, and its cloud ends each step in one cell.
    st, species = model()
    x, v, h = 5 // 2, 5 // 4, 1 // 4
    start = stored(COARSE, x) + v^2 / 2
    defect = work = 0 // 1
    for (k, new) in enumerate((FINE, COARSE, FINE))
        old = st.mesh
        before = stored(old, x) + v^2 / 2
        x, v = advance(old, x, v, h)
        step!(st, species, h)
        last = contents(composite_electrostatic_diagnostics(st, species).last_physical_step)
        after = stored(old, x) + v^2 / 2
        defect += after - before
        regrid!(st, species, new)
        change = stored(new, x) - stored(old, x)
        work += change
        @test (species[1].x[1][1], species[1].v[1][1]) == (x, v) && st.E == field(new, x)
        # The coarse patch holds means, so it does not depend on the mesh below it.
        @test patch_electric_field(st, 1) == field(COARSE, x)
        result = composite_electrostatic_diagnostics(st, species)
        clock = (result.time, result.step, result.epoch_start_time, result.epoch_start_step)
        @test clock == (k * h, k, k * h, k) && (result.epoch_step, result.regrid_count) == (0, k)
        @test (result.initial_energy, result.total_energy) == (start, after + change)
        @test (result.cumulative_physical_defect, result.cumulative_mesh_work) == (defect, work)
        @test result.accounting_defect == 0
        # The report of the last step keeps the mesh and the field of that step.
        record = result.last_physical_step
        @test record.state.configuration.refinements == old.refinements && record.global_step == k
        @test record.state.E == field(old, x) && isempty(differences(contents(record), last))
        @test result.last_regrid_report.mesh_work == change
    end
    before = saved_state(st, species)
    regrid!(step!(st, species, 0), species, st.mesh)
    @test isempty(differences(saved_state(st, species), before))
end

@testset "Cells with a large curvature of the field are refined" begin
    # The second differences are 1 and -1 in the cells 3 and 4, and 2 and -2 in 9 and 10.
    u = [0.0, 0, 0, 1, 1, 1, 1, 1, 1, 3, 3, 3]
    for (threshold, buffer, runs) in (
        (0.5, 0, ((1, 3, 4), (1, 9, 10))),
        (1.0, 0, ((1, 9, 10),)),
        (2.0, 5, ()),
        (0.5, 1, ((1, 2, 5), (1, 8, 11))),
        (0.5, 2, ((1, 1, 12),)),
        (1.0, typemax(Int), ((1, 1, 12),)),
    )
        @test H._dce_tagged_refinements(u, threshold, buffer) == runs
    end
    # An ion at 5/2 adds 0, 3/4, 1 and 1 to a field with constant slope. The second differences
    # are -1/2 and -1/4.
    st, species = model()
    adapt!(st, species; threshold = 3 / 8, buffer = 0)
    report = st.last_regrid_report
    @test (report.selection, report.threshold) == (:base_electric_curvature, 3 / 8)
    @test (st.mesh.refinements, st.E) == (FINE.refinements, field(FINE, 5 // 2))
    adapt!(st, species; threshold = 1.0)
    @test st.mesh.refinements == () && st.mesh_work == 0
end

@testset "A restart is exact on either mesh, and a damaged file is refused" begin
    function advance!(st, species)
        foreach(_ -> step!(st, species, 1 / 4), 1:2)
        return regrid!(st, species, isempty(st.mesh.refinements) ? FINE : COARSE)
    end
    regridded(new, name) = put(new, :last_regrid_report, name)
    check_restart(
        model,
        advance!;
        refused = [
            "contains unsupported fields" => s -> (; s..., extra = 0),
            "family/schema/configuration" => put(2, :schema_version),
            "ordinary exact-type Vectors" => put(E -> Float32.(E), :current, :E),
            "ordinary ordered particle records" => put((), :current, :species),
            "ordinary Vector particles" =>
                put(x -> [merge(p, (; weight = view(p.weight, :))) for p in x], :current, :species),
            "unsupported physical step report" => put(0, :current, :last_report),
            "numerical policy differs" => put(5, :current, :configuration, :nbase),
            "immutable canonical tuple" => put(collect, :current, :configuration, :refinements),
            "storage roles overlap" => s -> put(s.history.state.E, :current, :E)(s),
            "phase scalar types are invalid" => put(-1, :regrid_count),
            "global/epoch clock is inconsistent" => put(5, :epoch_start_step),
            "duration must be positive and <= time" => put(1.0, :last_dt),
            "retain a completed fixed duration" => put(0.0, :epoch_start_time),
            "retain its exact global origin" => put(1 / 4, :epoch_start_time),
            "cumulative energy accounting" => put(raise, :mesh_work),
            "mesh work or an epoch reset" => put(0, :regrid_count),
            "does not match the current epoch" => regridded(2, :regrid),
            "invalid topology provenance" => regridded(5, :before_leaves),
            "requires finite exact scalars" => regridded(1 // 0, :field_before),
            "mesh work/inventory report" => regridded(1, :particle_charge_change),
            "has adaptive selection metadata" => regridded(1, :buffer),
            "selection metadata is invalid" => regridded(:base_electric_curvature, :selection),
            "unknown dynamic composite regrid" => regridded(:other, :selection),
            "match its current physical state" =>
                regridded(raise, :kinetic_before) ∘ regridded(raise, :kinetic_after),
            "does not match current fields" => regridded(1, :max_gauss_residual),
            "physical history is missing" => put(nothing, :history),
            "invalid global/epoch provenance" => put(3, :history, :global_step),
            "global/epoch clock is inconsistent" => put(5, :history, :epoch_start_step),
            "must be a real fixed-duration step" => put(1 / 8, :last_dt),
            "changed the retained physical-step" => put(id -> id .+ 1, :current, :species, 1, :id),
        ],
    )
    # These records belong to other phases of a run.
    st, species = model()
    start = H._checkpoint_state(st, species)
    @test (start.integrator, start.schema_version) == (:dynamic_composite_es, 1)
    advance!(st, species)
    history = H._checkpoint_state(st, species).history
    regrid!(init!(st, species), species, FINE)
    step!(st, species, 1 / 4)
    for (message, damage) in (
        "stored-zero time" => put(1 / 4, :epoch_start_time),
        "inconsistent fixed-duration history" => put(1 / 8, :last_dt),
        "dynamic composite clock differs" => put(nextfloat, :time),
        "outside a regridded empty epoch" => put(history, :history),
        "global clock/history must be zero" => _ -> put(1.0, :time)(start),
        "cannot have physical-step energy" =>
            _ -> (put(raise, :physical_defect) ∘ put(lower, :mesh_work))(start),
        "detached from live/private/geometry" => put(st.E, :current, :E),
    )
        state = damage(H._checkpoint_state(st, species))
        check_rejected(message, st, species) do
            H._restore_checkpoint_state!(st, species, state)
        end
    end
    regrid!(st, species, COARSE)
    step!(st, species, 1 / 4)
    check_damage(
        (st, species),
        "dynamic composite clock differs" =>
            put(nextfloat, :epoch_start_time) ∘ regridded(nextfloat, :time),
    )
    check_stale_particles(st, species)
    H._restore_checkpoint_state!(st, species, start)
    @test isempty(differences(saved_state(st, species), saved_state(model()...)))
end

@testset "Invalid input and changes from outside are refused" begin
    st, species = model()
    step!(st, species, 1 / 4)
    other(n, L) = StaticAMRHierarchy1D(n, L, ())
    for (message, operation) in (
        "requires finite dt" => () -> step!(st, species, Inf),
        "must not round to zero" => () -> step!(st, species, 1 // big(10)^400),
        "duration is fixed after first success" => () -> step!(st, species, 1 / 8),
        "nearest rounding and gradual underflow" =>
            () -> without_subnormals(() -> step!(st, species, 1 / 4)),
        "species count is constructor-bound" => () -> init!(st, species[1:0]),
        "matching-precision interval" => () -> regrid!(st, species, other(4, 8.0f0)),
        "must preserve its base grid" => () -> regrid!(st, species, other(4, 9.0)),
        "finite and nonnegative" => () -> adapt!(st, species; threshold = NaN),
        "nonnegative Int-sized" => () -> adapt!(st, species; threshold = 1.0, buffer = -1),
    )
        check_rejected(operation, message, st, species)
    end
    function share!(st, species)
        species[1].v = species[1].v[[1, 2, 2]]
        return st._components[1] = H._sce_particle_arrays(species[1])
    end
    for (message, change!) in (
        "population count changed" => (_, species) -> pop!(species),
        "component binding layout changed" => (st, _) -> st._components[1] = (),
        "no longer match their epoch" => (st, _) -> st.E = copy(st.E),
        "immutable configuration changed" => (st, _) -> st.background_charge = 1.0,
        "object/order changed" => (_, species) -> species[1] = deepcopy(species[1]),
        "component identities changed" => (_, species) -> species[1].weight = [1.0],
        "particle count changed" =>
            (_, species) -> foreach(a -> push!(a, a[1]), H._sce_particle_arrays(species[1])),
        "physical/source values changed" => (_, species) -> species[1].weight[1] = 2,
        "storage roles overlap" => share!,
    )
        st, species = model()
        change!(st, species)
        @test_throws message step!(st, species, 1 / 4)
        @test_throws message H._checkpoint_state(st, species)
    end
    st, species = model()
    check_calls(
        st,
        species,
        () -> regrid!(st, species, FINE),
        () -> adapt!(st, species; threshold = 1.0),
    )
    st, none = model([ParticleSet{1,Float64}(0)])
    # The field of the plates alone has the means ±3/8 and ±1/8 in cells of width 2.
    @test step!(st, none, 1 / 4).initial_energy == 5 // 16
    st = DynamicCompositeElectrostaticPIC(COARSE, none; shape = YeeTriangularCloud(1 / 8))
    @test step!(init!(st, none), none, 1 / 4).initial_energy == 0
    unready = ion()
    check_inputs(
        "call init! before dynamic composite" => () -> step!(build(unready), unready, 1 / 4),
        "adaptive base field must be finite" => () -> H._dce_tagged_refinements([Inf], 1.0, 0),
    )
end
