# Fields whose refined cells take shorter steps. This file also covers the partitions, the
# interrupted steps, the changes of the mesh and the checkpoints of this model.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/adaptive_maxwell.jl")

const STEP = 1 / 64
# The waves of a refined diagonal medium need a shorter step.
const DIAGONAL = (permittivity = (2, 3, 4), permeability = (1, 3 // 2, 2), dt = STEP / 8)
costs(count) = [Int(i == 1) for i = 1:count]
energy(r) = r.electric_energy + r.magnetic_energy
stored(r) = r.initial_energy + r.splitting_work + r.rounding_work + get(r, :mesh_work, 0)
media_of(mesh) = layered(mesh)[(:permittivity, :permeability)]

@testset "The error is of second order in the step" begin
    topology = topology_of()
    b, e = adaptive_yee_curl(topology, smooth_edges(topology)), zeros(length(topology.edges))
    build(steps) = init!(AdaptiveMaxwellMultirate(topology; dt = STEP / steps), e, b)
    single = init!(AdaptiveMaxwellVacuum(topology), e, b)
    gaps = map((1, 2)) do steps
        coarse = build(steps)
        foreach(_ -> step_maxwell!(coarse), 1:steps)
        init!(single, e, b)
        foreach(_ -> step_maxwell!(single, STEP / 4steps), 1:4steps)
        largest(diagnose(coarse).electric - single.electric)
    end
    @test 3.9 < gaps[1] / gaps[2] < 4.1

    # A uniform magnetic field drives no current. The kicks of the two levels cancel only together.
    seamless = topology_of(; periodic = PERIODIC)
    uniform = flux(seamless, _ -> (2, 1, -1 / 2))
    gaps = map((1, 2)) do steps
        coarse = AdaptiveMaxwellMultirate(seamless; dt = STEP / 4steps)
        init!(coarse, zeros(length(seamless.edges)), uniform)
        foreach(_ -> step_maxwell!(coarse), 1:steps)
        largest(diagnose(coarse).electric)
    end
    @test 3.9 < gaps[1] / gaps[2] < 4.1

    # The step is symmetric in time: with a reversed magnetic field it leads back.
    model = build(1)
    there = diagnose(step!(model))
    intervals = [(level = 0, substeps = 1, dt = STEP), (level = 1, substeps = 2, dt = STEP / 2)]
    @test there.level_intervals == intervals
    @test (there.time, there.step, there.finest_step, there.last_dt) == (STEP, 1, 2, STEP)
    @test energy(there) == stored(there) && there.splitting_work != 0
    back = diagnose(step!(init!(model, there.electric, -there.magnetic), STEP))
    @test largest(back.electric - e) < 1e-15 && largest(back.magnetic + b) < 1e-14
end

@testset "Constant magnetic intensity at a refined material interface" begin
    refs = Tuple((0, (1, j, k)) for j = 1:2 for k = 1:2)
    mesh = yee_mesh(refs; periodic = (false, true, true))
    t = AdaptiveYeeTopology(mesh)
    # Tangential B changes by a factor of three inside each refined
    # parent. Tangential H and normal E are both constant.
    mu(x) = x < 1 // 2 ? 3 : 1
    permeability = [mu(x[1]) for x in mesh.lower]
    b = flux(t, x -> (0, 0, mu(x[1])))
    e = along(t, (1, 0, 0))
    for metric in (:standard, :slab_moments)
        st = AdaptiveMaxwellMultirate(
            t;
            dt = STEP / 4,
            permeability,
            metric,
            split = :parent_moments,
        )
        init!(st, e, b)
        for i = 1:2
            r = diagnose(advance_maxwell_subcycles!(st))
            if i == 1
                @test st._pending.flux == b
                @test st._pending.displacement == H._ayh_apply(st._field._hodge.electric, e)
            end
            @test r.electric == e && r.magnetic == b
            @test iszero(r.splitting_work) && iszero(r.rounding_work)
        end
        @test all(iszero, diagnose(st).magnetic_gauss)
        # Arbitrary face data must still have exactly the original summed load.
        f = st._field
        x = Q[mod(i, 7) - 3 for i in eachindex(b)]
        scratch = (zero(x), zeros(Q, 3), zeros(Q, 3))
        d = zero(e)
        for band in st._levels
            H._amr_maxwell_kick!(f, d, x, band, scratch, Q(1))
        end
        @test d == H._amv_adjoint_curl_load(f, x)
    end
end

@testset "Parent moments with an interrupted current and a changed partition" begin
    mesh = yee_mesh(CORNER)
    t = AdaptiveYeeTopology(mesh)
    j = current_on_small(mesh)
    e = along(t, (1, 2, 3)) .* eachindex(t.edges)
    b = adaptive_yee_curl(t, e)
    function fresh(; options...)
        model = AdaptiveMaxwellMultirate(
            t;
            dt = STEP / 8,
            sourced = true,
            split = :parent_moments,
            metric = :slab_moments,
            options...,
        )
        return init!(model, e, b, j.charge_before)
    end
    whole = diagnose(step!(fresh(), j))
    st = fresh(; partitions = 2)
    advance_maxwell_subcycles!(st, 1, j)
    check_damage(st, "differs from exact prefix replay" => put(raise, :pending, :flux, 1))
    check_reload(fresh, st, advance_maxwell_subcycles!)
    r = diagnose(repartition_maxwell!(st, 3))
    @test (r.electric, r.magnetic, r.last_work) == (whole.electric, whole.magnetic, whole.last_work)
    @test r.charge == j.charge_after && r.last_current_work == whole.last_current_work
    @test energy(r) == stored(r) - r.total_current_work
    check_rejected(() -> regrid!(st, yee_mesh()), "require fixed topology", st)
    for (other, message) in (
        (fresh(; split = :leaf), "integration policy"),
        (fresh(; metric = :standard), "policy, phase or precision"),
    )
        @test other !== st
        for (target, source) in ((other, st), (st, other))
            state = H._checkpoint_state(source)
            check_rejected(() -> H._restore_checkpoint_state!(target, state), message, target)
        end
    end
    original = fresh(; split = :leaf, metric = :standard)
    remeshed = H._checkpoint_state(regrid!(original, yee_mesh()))
    check_rejected(() -> H._restore_checkpoint_state!(st, remeshed), "require fixed topology", st)
    @test_throws "split must be" fresh(; split = :invalid)
    @test_throws "scalar media" fresh(; metric = :standard, permeability = (1, 2, 3))
    old = AdaptiveYeeTopology(mesh; legacy_numbering = true)
    @test_throws "local numbering" AdaptiveMaxwellMultirate(old; dt = STEP, split = :parent_moments)
end

@testset "A uniform current only lowers the electric field, partitions = $count" for count in
                                                                                     (nothing, 3)
    topology = topology_of(; periodic = PERIODIC)
    options = (sourced = true, partitions = count)
    model = AdaptiveMaxwellMultirate(topology; DIAGONAL..., options...)
    e, j = (1, -2, 1), (1 // 4, 1 // 2, -1 // 8)
    impulse = H._ayh_apply(model._field._hodge.electric, along(topology, j))
    charge = zeros(length(topology.vertices))
    current = AdaptiveYeeCurrent(topology, charge, charge, impulse)
    init!(model, along(topology, e), zeros(length(topology.faces)), charge)
    result = diagnose(step!(model, current))
    @test result.electric == along(topology, e .- j)
    @test all(iszero, result.magnetic)
    work = prod(Q.(SIZE)) * sum((2, 3, 4) .* j .* (e .- j .// 2))
    @test result.last_current_work == result.total_current_work == work
    @test iszero(result.splitting_work) && iszero(result.rounding_work)
end

@testset "Partitions and interruptions leave the step as it is, $name" for (name, options) in (
    ("even medium", (;)),
    ("uneven medium", media_of(box())),
    ("diagonal medium", DIAGONAL),
)
    mesh = box()
    topology, currents = AdaptiveYeeTopology(mesh), currents_on(mesh)
    magnetic = adaptive_yee_curl(topology, smooth_edges(topology))
    function opened(; choices...)
        choices = (; dt = STEP, sourced = true, options..., choices...)
        model = AdaptiveMaxwellMultirate(topology; choices...)
        return init!(model, currents[1].charge_before; magnetic)
    end
    names = (:electric, :magnetic, :charge, :last_work, :last_current_work, :time, :step)
    physical(model) = contents(diagnose(model)[names])
    agree(a, b) = isempty(differences(physical(a), physical(b)))

    whole, fresh = opened(), opened()
    result = diagnose(step!(whole, get(options, :dt, STEP), currents[1]))
    @test result.charge == currents[1].charge_after && gauss_holds(result)
    @test energy(result) == stored(result) - result.total_current_work

    split = opened(; partitions = 3)
    layout = diagnose(split).partition
    @test layout.requested == 3 && length(layout.groups) == 3
    for (rows, count) in (
        :leaves => length(topology.addresses),
        :electric_rows => length(topology.edges),
        :magnetic_rows => length(topology.faces),
        :charge_rows => length(topology.vertices),
    )
        @test sum(group -> getproperty(group, rows), layout.groups) == count
    end
    advance_maxwell_subcycles!(split, 1, currents[1])
    @test diagnose(split).pending == (completed = 1, remaining = 1)
    @test agree(split, fresh)
    discard_maxwell_subcycles!(split)
    @test !haskey(diagnose(split), :pending)
    # One leaf that costs more than all others gets a group of its own.
    repartition_maxwell!(split, 2; leaf_costs = 10^6 * costs(34))
    @test diagnose(split).partition.groups[1].leaves == 1
    advance_maxwell_subcycles!(split, 1, currents[1])
    @test agree(advance_maxwell_subcycles!(split), whole)
    foreach(model -> step!(model, currents[2]), (split, whole))
    @test agree(split, whole)
end

@testset "A new mesh keeps charge, flux and media, sourced = $sourced" for sourced in (true, false)
    fine, coarse = box(), box(())
    topology, target, currents = AdaptiveYeeTopology(fine), topology_of(()), currents_on(fine)
    options = (; dt = STEP, partitions = 3, leaf_costs = costs(34), sourced)
    model = AdaptiveMaxwellMultirate(topology; media_of(fine)..., options...)
    b = adaptive_yee_curl(topology, smooth_edges(topology))
    if sourced
        init!(model, currents[1].charge_before; magnetic = b)
        step!(model, currents[1])
    else
        step!(init!(model, smooth_edges(topology), b))
    end
    old = diagnose(model)
    @test regrid!(model, coarse) === model
    new = diagnose(model)
    @test (new.regrid_count, new.time, new.step, new.finest_step) == (1, STEP, 1, 2)
    @test new.mesh_work == energy(new) - energy(old)
    @test only(new.level_intervals) == (level = 0, substeps = 1, dt = STEP)
    @test H._amv_constitutive(model._field) == media_of(coarse)
    @test sum(model._partition.leaf_costs) == 1 && model._partition.requested == 3
    @test largest(new.magnetic_gauss) < 1e-13
    if sourced
        @test sum(new.charge) == CHARGE && gauss_holds(new)
        @test moment(target, new.charge) == CHARGE .* Q.(PLACES[2])
        @test new.last_current_work == old.last_current_work
    end
    after = diagnose(step!(model))
    @test (after.time, after.step, after.finest_step) == (2STEP, 2, 3)
    @test energy(after) == stored(after) - get(after, :total_current_work, 0)
    for refinements in (INNER, ())
        regrid!(model, box(refinements))
        again = diagnose(model)
        @test energy(again) == stored(again) - get(again, :total_current_work, 0)
    end
    regrid!(model, coarse)
    @test diagnose(model).regrid_count == 3
end

# The kinds of records: without and with a source, each also with a partition. A new mesh is
# tried with the first and the last kind.
const KINDS_OF_MODELS = (
    ("field", (;)),
    ("divided field", (; partitions = 3)),
    ("source", (; sourced = true)),
    ("divided source", (; sourced = true, partitions = 2, leaf_costs = costs(15))),
)
function started(options)
    mesh = yee_mesh(CORNER)
    choices = (; dt = STEP, media_of(mesh)..., options...)
    model = AdaptiveMaxwellMultirate(AdaptiveYeeTopology(mesh); choices...)
    get(options, :sourced, false) && return init!(model, current_on_small(mesh).charge_before)
    e = along(model._field.topology, (1, 2, 3)) .* eachindex(model._field.topology.edges)
    return init!(model, e, adaptive_yee_curl(model._field.topology, e))
end
on_fine(model) = length(model._field.topology.addresses) == 15
turn!(model) = regrid!(model, yee_mesh(on_fine(model) ? () : CORNER))
# The first step of a model with a source has a current.
function push_step!(model, steps = model._substeps)
    source = model._source
    first_one = source !== nothing && on_fine(model) && model._pending === nothing
    current = first_one ? current_on_small(yee_mesh(CORNER)) : nothing
    first_one && source.charge != current.charge_before && (current = nothing)
    return advance_maxwell_subcycles!(model, steps, current)
end

@testset "Restart of a $name" for (name, options) in KINDS_OF_MODELS
    for advance! in (push_step!, model -> push_step!(model, 1))
        check_restart(() -> started(options), advance!)
    end
    # On a new mesh, the plain field stops after a whole step. The divided source stops within a
    # step, and on a second new mesh, since the first one is too coarse for that.
    haskey(options, :partitions) == haskey(options, :sourced) || continue
    model = turn!(push_step!(started(options)))
    if isempty(options)
        check_reload(() -> started(options), model, push_step!)
    else
        push_step!(turn!(model), 1)
        check_reload(() -> started(options), model, st -> push_step!(st, 1))
    end
end

@testset "Damaged records of a completed step" begin
    field, source = started((; partitions = 3)), started((; sourced = true))
    shift = put(raise, :splitting_work) ∘ put(lower, :rounding_work)
    check_damage(field, "has work history" => shift)
    check_damage(source, "has source history" => put(raise, :source, :total_work))
    foreach(push_step!, (field, source))
    check_damage(
        field,
        "policy or configuration differs" => put(:other, :policy),
        "multirate checkpoint work types differ" => put(Q(-1), :initial_energy),
        "cumulative work differs" => put(raise, :splitting_work),
        "first macro work differs" => shift,
        "needs a completed macro boundary" => put(nothing, :latest),
        "macro step differs from replay" => put(x -> 2x, :latest, :electric),
        "partitioned checkpoint schema differs" => put(5, :schema_version),
        "work partition layout differs" => put(0, :partition, :requested),
        "leaf ownership differs" => put(reverse, :partition, :leaves),
    )
    check_damage(
        source,
        "source layout or work differs" => put(x -> Float64.(x), :source, :charge),
        "missing current cannot do work" => put(nothing, :source, :impulse),
        "impulse layout or activity differs" => put(x -> 0 * x, :source, :impulse),
        "first macro work differs" => shift,
    )
    foreach(model -> push_step!(model, 1), (field, source))
    check_damage(
        field,
        "pending phase or checkpoint schema differs" => put(5, :schema_version),
        "cursor is outside the current macro" => put(2, :pending, :completed),
        "differs from exact prefix replay" => put(raise, :pending, :flux, 1),
        "vacuum checkpoint contains a pending current" => put((; a = 1), :pending, :transition),
    )
    floats = put(x -> Float64.(x), :pending, :transition, :charge)
    check_damage(source, "pending current layout differs" => floats)
end

@testset "Damaged records of a new mesh" begin
    field, source = started((;)), started((; sourced = true))
    foreach(model -> turn!(push_step!(model)), (field, source))
    entry = (:retiming, 1)
    check_damage(
        field,
        "checkpoint policy, layout or work differs" => put(:other, :policy),
        "origin mesh or medium differs" => put(2.0, :origin, :c),
        "regrid calendar is stale" => put(raise, entry..., :clock, :time),
        "regrid energies are invalid" => put(Q(-1), entry..., :work, :before),
        "needs a canonical changed mesh" => put(CORNER, entry..., :refinements),
        "cadence differs from its levels" => put(raise, entry..., :substeps),
        "cumulative mesh work differs" => put(raise, :mesh_work),
        "target schedule or transfer work differs" => put(raise, entry..., :work, :corrected),
        "cumulative physical energy differs" => put(raise, :splitting_work),
        "needs an active-mesh macro opening phase" => put(field._hierarchy_changes, :latest),
    )
    opening = :source_opening
    check_damage(
        source,
        "source regrid index differs" => put(0, opening, :first_transfer),
        "source regrid opening energy differs" => put(raise, opening, :splitting_work),
        "lacks its latest macro witness" => put(nothing, opening, :latest),
        "pre-regrid source macro differs" => put(x -> 2x, opening, :latest, :electric),
        "sourced transfer or retiming differs" => put(raise, entry..., :work, :corrected),
        "last regrid opening differs" => put(x -> 2x, :opening_electric),
    )
    foreach(push_step!, (field, source))
    shift = put(raise, :splitting_work) ∘ put(lower, :rounding_work)
    opened = put(x -> 2x, :latest, :electric)
    check_damage(field, "first macro opening differs from the regrid" => opened)
    check_damage(source, "first retimed macro work differs" => shift)
    push_step!(field)
    check_damage(field, "active-mesh macro differs from replay" => opened)

    # Before the first vacuum step, regrids can change mesh work only. A balanced shift must
    # fail even when replay must first rebuild a partition and resume a pending fine interval.
    options = (; partitions = 2)
    early = push_step!(turn!(turn!(started(options))))
    check_damage(early, "first retimed macro work differs" => shift)
    push_step!(early, 1)
    check_damage(early, "first retimed macro work differs" => shift)
    check_reload(() -> started(options), early, st -> push_step!(st, 1))
end

@testset "Invalid models, currents and steps" begin
    mesh = box()
    topology, currents = AdaptiveYeeTopology(mesh), currents_on(mesh)
    build(; options...) = AdaptiveMaxwellMultirate(topology; dt = STEP, options...)
    weighted(x) = () -> build(; partitions = 2, leaf_costs = x)
    check_inputs(
        "needs a represented finest interval below CFL" => () -> build(; dt = 1),
        "kick interval exceeds the bound at level 0" => () -> build(; dt = 0.05),
        "schedule exceeds max_substeps" => () -> build(; max_substeps = 1),
        "leaf costs require a partition policy" => () -> build(; leaf_costs = costs(34)),
        "logical partitions must be a positive integer" => () -> build(; partitions = 0),
        "logical partitions must be a positive integer count" => () -> build(; partitions = true),
        "requires a leaf-cost vector" => weighted(3),
        "leaf costs must be nonnegative" => weighted(-costs(34)),
    )
    field, source = build(), build(; sourced = true, partitions = 2)
    charge = currents[1].charge_before
    init!(source, charge)
    e = zeros(length(topology.edges))
    b = zeros(length(topology.faces))
    foreign = currents_on(box(()))[1]
    invalid = (
        (field, "prescribed charge requires sourced=true") => () -> init!(field, charge),
        (field, "prescribed charge requires sourced=true") => () -> init!(field, e, b, charge),
        (field, "prescribed current requires sourced=true") => () -> step!(field, currents[1]),
        (field, "requires its fixed macro duration") => () -> step!(field, STEP / 2),
        (field, "must preserve domain and boundaries") =>
            () -> regrid!(field, box(; periodic = PERIODIC)),
        (source, "needs a positive duration") => () -> step!(source, 0, currents[1]),
        (source, "starts at a different nodal charge") => () -> step!(source, currents[2]),
        (source, "belongs to a different topology") => () -> step!(source, foreign),
        (source, "invalid count of remaining") => () -> advance_maxwell_subcycles!(source, 3),
        (source, "invalid count of remaining") =>
            () -> advance_maxwell_subcycles!(source, true),
    )
    for ((model, message), operation) in invalid
        check_rejected(operation, message, model)
    end
    @test step!(source, 0) === source
    # Without a given charge, the field itself defines it.
    moving = smooth_edges(topology)
    r = diagnose(init!(build(; sourced = true), moving, b))
    @test all(iszero, r.electric_gauss_defect) && any(!iszero, r.charge)

    advance_maxwell_subcycles!(source, 1, currents[1])
    for (message, operation) in (
        "finish or discard pending" => () -> step!(source),
        "finish or discard pending" => () -> init!(source, charge),
        "finish or discard pending" => () -> regrid!(source, box(())),
        "finish or discard pending" => () -> repartition_maxwell!(source, 3),
        "already owns its current transition" =>
            () -> advance_maxwell_subcycles!(source, 1, currents[1]),
    )
        check_rejected(operation, message, source)
    end
    source._busy[] = true
    for operation in (
        () -> init!(source, charge),
        () -> init!(source, e, b, charge),
        () -> step!(source),
        () -> advance_maxwell_subcycles!(source),
        () -> discard_maxwell_subcycles!(source),
        () -> repartition_maxwell!(source, 3),
        () -> regrid!(source, mesh),
        () -> diagnose(source),
        () -> H._checkpoint_state(source),
        () -> H._restore_checkpoint_state!(source, nothing),
    )
        @test_throws "already has an active operation" operation()
    end
end
