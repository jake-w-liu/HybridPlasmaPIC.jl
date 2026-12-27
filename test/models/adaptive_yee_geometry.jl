# The schema describes storage. The policy also fixes the physical meaning
# of the cochains, including their energy and particle interpolation.
include("support/adaptive_yee_hybrid.jl")
include("support/saved_states.jl")
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

function moving(legacy_numbering)
    topology = AdaptiveYeeTopology(yee_mesh(); legacy_numbering)
    e = along(topology, (1, -2, 3)) .* eachindex(topology.edges)
    model = AdaptiveMaxwellMultirate(topology; dt = STEP / 16)
    return init!(model, e, adaptive_yee_curl(topology, e))
end

function check_mismatch(left, right)
    a, b = H._checkpoint_state(left), H._checkpoint_state(right)
    @test a.schema_version == b.schema_version
    check_rejected(() -> H._restore_checkpoint_state!(left, b), "legacy_numbering=false", left)
    check_rejected(() -> H._restore_checkpoint_state!(right, a), "legacy_numbering=true", right)
end

@testset "Historical geometry survives transfer and a pending interval" begin
    old, new = moving(true), moving(false)
    check_mismatch(old, new)
    for model in (old, new)
        regrid!(step!(model), yee_mesh(CORNER))
    end
    check_mismatch(old, new)
    a, b = H._checkpoint_state(old), H._checkpoint_state(new)
    @test a.field.policy === :constant_consistent_yee_hodge_exact_kdk_v1
    @test b.field.policy === :constant_consistent_yee_hodge_exact_kdk_v2
    @test !haskey(a.origin, :geometry_policy)
    @test b.origin.geometry_policy === :leaf_local_order_v2
    check_damage(
        old,
        "regrid calendar is stale" => put(raise, :retiming, 1, :clock, :time),
        "cumulative mesh work differs" => put(raise, :mesh_work),
    )
    check_damage(
        new,
        "geometry policy is unknown" => put(:other, :origin, :geometry_policy),
        "legacy_numbering=true" => put(a.field.policy, :field, :policy),
    )
    partial!(m) = advance_maxwell_subcycles!(m, 1)
    check_reload(() -> moving(true), partial!(old), partial!)
    @test H._checkpoint_state(old).field.policy === a.field.policy
end

@testset "A path current must use its field's geometry" begin
    mesh = yee_mesh()
    coupling = AdaptiveYeeCoupling(mesh; legacy_numbering = true)
    path = AdaptiveYeeTrajectory((0.125, 0.25, 0.125), (0.25, 0.5, 0.125), 1)
    topology = AdaptiveYeeTopology(mesh)
    n = length(topology.vertices)
    current = adaptive_yee_deposit_current(coupling, [path]; stationary_charge = fill(-1 // n, n))
    model = AdaptiveMaxwellSourced(topology)
    e, b = zeros(length(topology.edges)), zeros(length(topology.faces))
    init!(model, e, b, current.charge_before)
    check_rejected(() -> step_maxwell!(model, STEP, current), "different topology", model)
end

@testset "The hybrid origin must use its target's geometry" begin
    old = step!(at_rest(legacy_numbering = true))
    new = step!(at_rest())
    check_mismatch(old, new)
    check_damage(
        old,
        "differs from its latest step replay" => put(raise, :phase, :receipt, :coupled_evaluations),
    )
    foreach(model -> regrid!(model, yee_mesh(CORNER)), (old, new))
    check_mismatch(old, new)
    a, b = H._checkpoint_state(old), H._checkpoint_state(new)
    @test !haskey(a.configuration, :geometry_policy)
    @test b.configuration.geometry_policy === :leaf_local_order_v2
    check_damage(new, "legacy_numbering=true" => put(a.origin, :origin))
    check_damage(old, "remesh checkpoint receipt differs" => put(raise, :last_regrid, :step))
    check_reload(() -> at_rest(; mesh = yee_mesh(CORNER), legacy_numbering = true), old, step!)
    @test !haskey(H._checkpoint_state(old).configuration, :geometry_policy)
end
