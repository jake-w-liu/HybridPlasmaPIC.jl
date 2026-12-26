# Checkpoints of the adaptive Yee hybrid model. Saving and loading repeat the last step, so
# most plasmas here rest, which makes a step cheap.
include("support/adaptive_yee_hybrid.jl")
include("support/saved_states.jl")

const NEUTRAL = RESTING[2:2]
const TENSOR = (tensor = ((1, 1 // 2, 0), (1 // 2, 1 // 4, 0), (0, 0, 1)), displacement = 1 // 4)
const SPITZER = (reference_temperature = 1, reference_diffusivity = 1 / 4, maximum_diffusivity = 1)
const PULSE = (times = (0.0, 4STEP), gains = (0, 1))
# With the electron number 3 at each node, the pressure field has exact numbers and no curl.
const TRACER = 3 * (1:8)

@testset "Documented format numbers" begin
    # docs/ADAPTIVE_YEE_HYBRID_PIC.md lists the numbers for a given density, for a density of
    # the ion paths and for a file with a new mesh. Local ion intervals add 128 to the last two.
    heat, leafwise = (; electron_heat = 1), (1:8) .// 4
    law(electron_diffusivity) = (; heat..., electron_diffusivity)
    friction, power = (; resistivity = 1), (; electron_heat_power_density = 1)
    tracer, conduction = (; electron_entropy = TRACER), (; electron_diffusivity = 1 / 16)
    aligned(parallel_diffusivity) = law((; parallel_diffusivity, displacement = 1 / 4))
    cases = (
        (;) => 1,
        friction => 4,
        (; friction..., heat...) => 7,
        (; friction..., law(1)...) => 10,
        (; friction..., law(leafwise)...) => 13,
        law(leafwise) => 16,
        (; law(1)..., electron_heat_flux_cap = 1) => 19,
        law(SPITZER) => 22,
        law((; SPITZER..., discretization = :face_temperature)) => 25,
        law(TENSOR) => 28,
        (; heat..., power...) => 31,
        (; heat..., power..., electron_heat_envelope = PULSE) => 34,
        aligned(1 / 4) => 39,
        aligned(SPITZER) => 42,
        (; law(1)..., electron_diffusion_substeps = 2) => 45,
        (; heat..., electron_heat_sources = ((; power_density = 1),)) => 48,
        (; electron_pressure = 1) => 36,
        tracer => 50,
        law((coefficient = 1, reconstruction = :limited_linear)) => 61,
        (; tracer..., power...) => 52,
        (; tracer..., power..., friction...) => 54,
        (; tracer..., conduction...) => 56,
    )
    for (options, number) in cases
        context = yee(UNIFORM, NEUTRAL, PATH; options...)._state[]
        heating, pressure = context.phase.electron_heat !== nothing, context.pressure
        laws = (context.diffusion, context.external_heat, H._ayhy_pressure_setting(pressure))
        conduction = context.adiabatic_conduction
        closure = (; adiabatic = H._ayhym_adiabatic(context), conduction)
        function fixed(density; more...)
            arguments = (context.operator, density, heating, laws...)
            return first(H._ayhym_checkpoint_format(arguments...; closure..., more...))
        end
        regridded(; more...) =
            first(H._ayhym_regrid_format(context.operator, heating, laws...; closure..., more...))
        numbers = (fixed(PATH), regridded())
        @test numbers == (number + 1, number + 2)
        locals = (fixed(PATH; ion_substeps = 1), regridded(; ion_substeps = 1))
        @test locals == (number == 1 ? (59, 60) : numbers .+ 128)
        # Electrons with a pressure of their own need the density of the ion paths.
        number in (36, 50, 52, 54, 56) || @test fixed(Q[1]) == number
    end
end

# A record continues in a new model exactly as in the old one.
function check_record(model, fresh)
    restored = H._restore_checkpoint_state!(fresh, H._checkpoint_state(model))
    state(model) = contents(H._checkpoint_state(model))
    @test isempty(differences(state(restored), state(model)))
    @test isempty(differences(state(step!(restored)), state(step!(model))))
end

@testset "A moving plasma" begin
    build(density; options...) = yee(
        shear,
        STREAMS,
        density;
        atol = 1e-3,
        resistivity = 1 / 16,
        electron_heat = 1,
        options...,
    )
    check_record(step!(build(DENSITY)), build(DENSITY))
    # Two species with several intervals in the refined cell.
    species(numbers = [1, 2, 1, 2, 1, 2, 1, 2]) =
        build(named(numbers); mesh = yee_mesh(CORNER), ion_substeps = 2)
    model = step!(species())
    @test diagnose(model).ion_exchange.ion_work < 0
    @test_throws "configuration differs" H._restore_checkpoint_state!(
        species(fill(1, 8)),
        H._checkpoint_state(model),
    )
    check_record(model, species())
end

@testset "Friction, a pulsed source and conduction in a given density" begin
    options = (resistivity = 1, electron_heat = 1:8, electron_diffusivity = TENSOR)
    pulse = (electron_heat_power_density = 1, electron_heat_envelope = PULSE)
    entry(name) = (:phase, :electron_heat, name)
    build() = at_rest(; options..., pulse...)
    check_restart(build, step!)
    check_damage(
        step!(build()),
        "schema or policy differs" => put(0, :schema_version),
        "configuration differs" => put(2STEP, :configuration, :dt),
        "phase keys differ" => put(phase -> (; phase..., other = 1), :phase),
        "phase storage types differ" => put(n -> Int32(n), :phase, :step),
        "clock must be nonnegative and finite" => put(-1, :phase, :step),
        "clock must be nonnegative and finite" => put(Inf, :phase, :time),
        "stationary checkpoint has step history" => put(0, :phase, :step),
        "requires its latest step history" => put(nothing, :phase, :receipt),
        "receipt is outside its phase" => put(2STEP, :phase, :receipt, :dt),
        "electric cochain differs" => put(e -> e[2:end], :phase, :electric),
        "resistive work is invalid" => put(Q(-1), :phase, :ohmic, :joule_work),
        "contains invalid electron heat" => put(heat -> heat .- 100, entry(:energy)...),
        "preceding electron heat differs" => put(nothing, entry(:previous)...),
        "electron heat balance differs" => put(heat -> heat .+ 1, entry(:energy)...),
        "contains invalid electron diffusion" => put(row -> row .+ 1, :phase, :electron_diffusion),
        "paths differ from its ion phase" => put(1 // big(0), :phase, :paths, 1, :charge),
        "path count differs" => put(paths -> paths[1:1], :phase, :paths),
        "changed the ion count" => put(ions -> ions[1:1], :phase, :previous, :ions),
        "clock differs from fixed-step replay" => put(time -> 2time, :phase, :time),
        "differs from its latest step replay" => put(e -> e .+ 1, :phase, :electric),
    )
end

@testset "Limited transverse reconstruction survives restart and remeshing" begin
    law = (coefficient = (1, 0, 0), reconstruction = :limited_linear)
    mesh = yee_mesh(CORNER)
    build(coefficient = law) = at_rest(
        PATH;
        mesh,
        electron_heat = 1:15,
        electron_diffusivity = coefficient,
        electron_heat_flux_cap = 1,
    )
    check_restart(build, step!)
    model = step!(build())
    prior = step!(build(law.coefficient))
    @test H._checkpoint_state(model).schema_version == 62
    for (target, source) in ((model, prior), (prior, model))
        file = H._checkpoint_state(source)
        check_rejected(
            () -> H._restore_checkpoint_state!(target, file),
            "schema or policy differs",
            target,
        )
    end
    check_damage(
        model,
        "configuration differs" =>
            put(:other, :configuration, :electron_diffusivity, :reconstruction),
        "contains invalid electron diffusion" => put(raise, :phase, :electron_diffusion, 1),
    )
    regrid!(model, yee_mesh())
    @test H._checkpoint_state(model).schema_version == 63
    fresh = at_rest(PATH; electron_heat = 0, electron_diffusivity = law, electron_heat_flux_cap = 1)
    check_record(model, fresh)
end

@testset "Electron pressure in the density of the ion paths" begin
    sources = ((power_density = 1, envelope = PULSE), (; power_density = 1))
    options = (electron_entropy = TRACER, resistivity = 1, electron_diffusivity = 1 / 16)
    build() = yee(UNIFORM, NEUTRAL, PATH; options..., electron_heat_sources = sources)
    check_restart(build, step!)
    less, more = values -> values .- 100, values -> values .+ 1
    adiabatic(change, name) = put(change, :phase, :electron_adiabatic, name)
    heater(change, name) = put(change, :phase, :electron_adiabatic_heat, name)
    conduction(change, name) = put(change, :phase, :electron_adiabatic_conduction, name)
    check_damage(
        step!(build()),
        "path density storage differs" => put(n -> n[2:end], :phase, :ion_charge_density),
        "path density is inconsistent" => put(more, :phase, :ion_charge_density),
        "inadmissible adiabatic storage" => adiabatic(less, :entropy_after),
        "adiabatic work or tracer does not close" => adiabatic(more, :entropy_after),
        "inadmissible adiabatic heater storage" => heater(less, :leaf_heat),
        "adiabatic leaf source split differs" => heater(more, :leaf_heat),
        "changed an inadmissible tracer row" => heater(s -> s / 2, :entropy_after),
        "adiabatic heater work does not close" => heater(more, :nodal_heat),
        "inadmissible conduction storage" => conduction(less, :entropy_after),
        "conduction reversed a transfer" => conduction(-, :nodal_heat),
        "conductive heat or energy balance differs" => conduction(raise, :energy_after),
    )
    barotropic() = yee(UNIFORM, NEUTRAL, PATH; electron_pressure = 1)
    check_restart(barotropic, step!)
    check_damage(
        step!(barotropic()),
        "configuration differs" => put(raise, :configuration, :electron_pressure),
        "pressure state or work differs" => put(raise, :phase, :electron_pressure, :ion_work),
    )
end

@testset "Local ion intervals" begin
    # The first ion takes two intervals in the refined cell, and the second one takes one.
    ions = [ion((0.25, 0.5, 0.125), (0.25, 0.5, 0.25); q = 0.0); NEUTRAL]
    options = (mesh = yee_mesh(CORNER), ion_substeps = 2, resistivity = 1)
    build() = yee(UNIFORM, ions, named([1, 2]); options...)
    duration(k) = (:phase, :ion_substeps, :durations, k)
    check_restart(build, step!)
    # Resistive friction with path density has the number 5, and the names of species add 256.
    @test H._checkpoint_state(build()).schema_version == 5 + 128 + 256
    check_damage(
        step!(build()),
        "ion exchange is invalid" => put(1 // big(0), :phase, :ion_exchange, :ion_work),
        "local ion segment inventory differs" => put(raise, :phase, :ion_substeps, :counts, 1),
        "local ion duration is invalid" => put(0.0, duration(1)...),
        "interval is off its dyadic clock" => put(STEP / 3, duration(1)...),
        "interval is misaligned" => put(STEP, duration(2)...),
        "do not cover the macro step" => put(STEP / 2, duration(3)...),
    )
end

# Two changes of the mesh after a step. The file repeats them from the state before the first.
moved!(model) = regrid!(regrid!(model, yee_mesh(CORNER)), yee_mesh())

@testset "Earlier coupled evaluation counts" begin
    # On the old wire layout only the physical phase had a count. A remesh
    # carries that phase in its origin, along with the old configuration.
    without_policy(config) = Base.structdiff(config, (; coupled_trial_policy = 0))
    legacy = put(without_policy, :configuration)
    extra = put(raise, :phase, :receipt, :coupled_evaluations)
    model = step!(at_rest())
    check_damage(
        model,
        "differs from its latest step replay" => extra,
        "legacy coupled evaluation count differs" => legacy,
        "legacy coupled evaluation count differs" => legacy ∘ extra ∘ extra,
        "differs from its latest step replay" => legacy ∘ extra ∘ put(raise, :phase, :electric, 1),
    )
    for remesh in (false, true)
        remesh && moved!(model)
        saved = H._checkpoint_state(model)
        change = remesh ? put(origin -> legacy(extra(origin)), :origin) : extra
        old = legacy(change(saved))
        restored = H._restore_checkpoint_state!(at_rest(), old)
        @test isempty(differences(contents(saved), contents(H._checkpoint_state(restored))))
        @test diagnose(step!(restored)).receipt.coupled_evaluations == 1
    end
end

@testset "A new mesh before the next step" begin
    heated = (resistivity = 1, electron_heat = 1, electron_diffusivity = 1 / 4)
    options = (electron_entropy = TRACER, resistivity = 1, electron_diffusivity = 1 / 16)
    power = (; electron_heat_power_density = 1)
    builders = (
        () -> yee(UNIFORM, NEUTRAL, PATH; options..., power...),
        () -> yee(UNIFORM, NEUTRAL, PATH; electron_pressure = 1),
        () -> yee(UNIFORM, NEUTRAL, named([1]); heated..., power..., ion_substeps = 2),
    )
    for build in builders
        model = step!(build())
        before = diagnose(model; electron_flow = true)
        moved!(model)
        # The state after the change of the mesh still reports the last interval in full.
        after = diagnose(model; electron_flow = true)
        @test after.physical_refinements == ()
        for name in keys(before)
            occursin(r"^(receipt|ohmic|ion_sub|ion_ex|electron_(?!external))", String(name)) ||
                continue
            part = after[Symbol(:last_physical_, name)]
            @test isempty(differences(contents(part), contents(before[name])))
        end
        haskey(before, :ion_substeps) && @test after.last_physical_ion_paths == before.paths
        check_record(model, build())
    end

    origin, report = (:origin, :configuration), :last_regrid
    later = put(2STEP, :phase, :time) ∘ put(2STEP, report, :time)
    unsorted = ((0, (2, 1, 1)), (0, (1, 1, 1)))
    check_damage(
        moved!(step!(first(builders)())),
        "remesh checkpoint schema or work differs" => put(Tuple[], :meshes),
        "remesh target configuration differs" => put(2STEP, :configuration, :dt),
        "remesh checkpoint has a physical increment" => put(e -> e .+ 1, :phase, :electric),
        "remesh checkpoint receipt differs" => put(raise, report, :step),
        "invalid electron pressure mesh work" => put(raise, report, :electron_pressure, :mesh_work),
        "clock differs from fixed-step replay" => later,
        "origin has a different Hall policy" => put(0, :origin, :schema_version),
        "origin configuration differs" => put(2STEP, origin..., :dt),
        "origin has invalid density storage" => put(1, origin..., :background_charge_density),
        "origin has invalid resistivity storage" => put(1.0, origin..., :resistivity),
        "remesh changed the physical clock" =>
            later ∘ put(2, :phase, :step) ∘ put(2, report, :step),
        "checkpoint mesh is not canonical" => put(unsorted, :meshes, 1),
        "differs from exact transfer replay" => put(raise, :mesh_work),
    )
end
