# Electrons as a fluid with finite mass in the fields of a periodic Yee line.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/yee_electron_fluid.jl")

const DT = 1 / 8
const GAS = (; adiabatic_index = 5 / 3)
const TENSOR = (; ten_moment = true)
const CLOUDS = (; clouds = true)
const ALIGNED = (parallel = 1, perpendicular = 1 / 8, magnetic_scale = 1 / 2)
# Some faces are colder than the reference and some are hotter.
const WARM = (; ALIGNED..., reference_temperature = 0.7)
const LOCAL = (coefficient = 1, maximum_rate = 4 / 3)
isotropic(rate) = (; electron_isotropization_rate = rate)
gyrotropic(rate) = (; electron_gyrotropization_rate = rate)
conducting(law; more...) = (; electron_conductivity = law, more...)

# The first name is the number of the format of a file.
const FLUIDS = (
    "18" => (;),
    "18, ions" => CLOUDS,
    "2" => (; pressure_coefficient = 1 / 2),
    "3" => (; pressure_coefficient = 1 / 2, CLOUDS...),
    "4" => GAS,
    "5" => (; GAS..., conducting(1)...),
    "15" => (; GAS..., conducting(1; electron_heat_flux_limit = 1 / 4)...),
    "16" => (; GAS..., conducting(ALIGNED)...),
    "17" => (; GAS..., conducting(WARM; electron_heat_flux_limit = 1 / 4)..., CLOUDS...),
    "6" => (; TENSOR..., CLOUDS...),
    "7" => (; TENSOR..., isotropic(2)...),
    "8" => (; TENSOR..., conducting(1)...),
    "9" => (; TENSOR..., conducting(WARM)...),
    "10" => (; TENSOR..., isotropic((; coefficient = 1 / 2))..., conducting(1)...),
    "11" => (; TENSOR..., gyrotropic(3)...),
    "12" => (; TENSOR..., gyrotropic(LOCAL)...),
    "13" => (; TENSOR..., isotropic(2)..., gyrotropic(LOCAL)..., CLOUDS...),
    "14" => (; TENSOR..., conducting(ALIGNED; electron_heat_flux_cap = 1 / 8)...),
)
const LAWS = Dict(FLUIDS)

@testset "Two steps, $name" for (name, laws) in FLUIDS
    model = start(; laws...)
    @test maxwell_cfl(model) == 1 / 2
    s = setup(model, laws)
    @test near(sum(s.E[1]) / s.n, 1 / 4, Float64)
    @test near(gauss(s), zeros(Q, s.n), Float64)
    check_step(model, laws, DT)
    check_step(model, laws, DT)
end

@testset "Two steps with Float32, $name" for name in ("18, ions", "17", "13")
    model = start(; T = Float32, LAWS[name]...)
    check_step(model, LAWS[name], DT)
    check_step(model, LAWS[name], DT)
end

@testset "Pressures without a magnetic field, $name" for name in ("7", "11", "13")
    check_step(start(; magnetic = 0, LAWS[name]...), LAWS[name], DT)
end

@testset "A uniform plasma oscillates" begin
    model = YeeColdElectronFluid(
        grid(Float64, (2,), (1,), (:periodic,));
        ion_charge = [2, 2],
        electron_mass = 1 / 2,
        mean_electric_x = 1,
    )
    model.density .= 2
    init!(model)
    # The step turns the oscillation by a fixed angle, which is dt times its frequency 2 at first.
    angle = 2asin(2 * DT / 2)
    foreach(_ -> step!(model, DT), 1:20)
    @test model.fields.E[1] ≈ fill(cos(20angle), 2) rtol = 1e-13
    @test model.density == [2, 2]
end

@testset "A fluid at rest stays at rest" begin
    model = YeeColdElectronFluid(
        grid(Float64, (4,), (1,), (:periodic,));
        ion_charge = ones(4),
        electron_mass = 1,
    )
    model.density .= 1
    init!(model)
    before = contents(model.density, model.momentum, model.fields)
    step!(model, DT)
    @test isempty(differences(before, contents(model.density, model.momentum, model.fields)))
end

@testset "A stale longitudinal field cannot start a step" for clouds in (false, true)
    model = start(; clouds)
    # Changing one sign preserves field energy and total charge. The field
    # jump at both neighboring nodes is incompatible with the stored density.
    ex = model.fields.E[1]
    i = argmax(abs.(ex))
    @test abs(ex[i]) >= 1 / 4
    ex[i] = -ex[i]
    before = contents(H._checkpoint_state(model))
    @test_throws "Gauss receipt differs" diagnose(model)
    @test_throws "Gauss receipt differs" step!(model, DT)
    @test isempty(differences(contents(H._checkpoint_state(model)), before))
    init!(model)
    @test step!(model, DT) === model
end

"Changes of a file that belong to the laws of a model."
function damages(laws)
    rows = Pair[]
    history(place...) = put(raise, :history, place...)
    if haskey(laws, :clouds)
        ion(place...) = put(raise, :ions, place...)
        append!(
            rows,
            [
                "ion energy differs from the saved history" => ion(:species, 1, :v, 1, 1),
                "counts, charges and masses must match" => ion(:species, 1, :q),
                "work identity differs" => ion(:history, :last, :lorentz_work),
                "inventory differs" => put(list -> list[1:1], :ions, :species),
                "first mobile ion receipt" =>
                    ion(:history, :last, :lorentz_work) ∘ ion(:history, :last, :kinetic_change),
            ],
        )
    end
    if haskey(laws, :ten_moment)
        relaxing = haskey(laws, :electron_isotropization_rate)
        turning = haskey(laws, :electron_gyrotropization_rate)
        place = relaxing || turning ? :tensor_source_storage : :tensor_rotation_storage
        push!(rows, "first source receipt must equal" => put(raise, place, :last, 1))
        replayed = "differs from replay" => put(nextfloat, :pressure_tensor, 4, 1)
        if haskey(laws, :electron_conductivity)
            push!(rows, "conductive and final-source replay" => last(replayed))
        elseif turning
            push!(rows, replayed)
            opening = put(raise, :tensor_source_inputs, :first, :pressure, 1, 1)
            push!(rows, "opening pressure differs" => opening)
        end
    elseif haskey(laws, :adiabatic_index)
        push!(rows, "differs from its work history" => put(raise, :internal_energy, 1))
        if haskey(laws, :electron_conductivity)
            storage = put(raise, :conduction, :history, :last_storage_energy)
            push!(rows, "differs from its face update" => put(raise, :conduction, :before, 1))
            push!(rows, "receipts differ from their heat update" => storage)
        end
    elseif haskey(laws, :pressure_coefficient)
        push!(rows, "fluid work ledger does not close" => history(:last, :lorentz_work))
    else
        both = history(:last, :kinetic_change) ∘ history(:last, :lorentz_work)
        append!(
            rows,
            [
                "schema or stage policy" => put(raise, :schema_version),
                "retired nodal" => put(:periodic_cloud_cold_ions_v3, :integrator_policy),
                "coefficients differ" => put(raise, :config, :electron_mass),
                "clock differs from its fixed-step" => put(raise, :time),
                "strictly positive" => put(-, :density, 1),
                "constant longitudinal B" => put(raise, :fields, :B, 1, 1),
                "does not match physical state" => put(raise, :momentum, 1, 1),
                "work ledger does not close" => history(:last, :kinetic_change),
                "first-step source history" => both,
            ],
        )
    end
    return rows
end

@testset "A run continues from a file, $name" for (name, laws) in FLUIDS
    refused = damages(laws)
    check_restart(() -> start(; laws...), model -> step!(model, DT); refused)
    number = parse(Int, first(split(name, ",")))
    @test H._checkpoint_state(start(; laws...)).schema_version == number
end

@testset "The preceding energies must be physical" begin
    model = start(; LAWS["17"]...)
    step!(step!(model, DT), DT)
    state = diagnose(model)
    @test !iszero(first(model.fields.B[1]))
    # Alter the last work and change together so the work equations still
    # balance, while preserving every cumulative receipt and the endpoint.
    function negative_kinetic(energy)
        return work -> begin
            delta = energy + 1 - work.kinetic_change
            merge(work, (kinetic_change = energy + 1, lorentz_work = work.lorentz_work + delta))
        end
    end
    function zero_thermal(work)
        delta = state.internal_energy - work.internal_change
        return merge(
            work,
            (internal_change = state.internal_energy, lorentz_work = work.lorentz_work + delta),
        )
    end
    check_damage(
        model,
        "below longitudinal B energy" => put(state.field_energy, :history, :last, :field_change),
        "electron-fluid history implies negative" =>
            put(negative_kinetic(state.kinetic_energy), :history, :last),
        "positive preceding internal energy" => put(zero_thermal, :history, :last),
        "mobile ion history implies negative" =>
            put(negative_kinetic(state.ion_kinetic_energy), :ions, :history, :last),
    )
end

@testset "A file of an initial state, $name" for name in ("18, ions", "15", "8", "12")
    initial, model = start(; LAWS[name]...), start(; LAWS[name]...)
    before = saved_state(initial)
    step!(model, DT)
    in_directory() do directory
        path = joinpath(directory, "initial")
        save_checkpoint(path, initial)
        load_checkpoint!(model, path)
    end
    @test isempty(differences(saved_state(model), before))
    # The charges are as before, but not the field of the first step.
    shift = put(E -> E .+ 1, :fields, :E, 1)
    check_damage(initial, "does not match physical state" => shift)
end

function changed_ion(; q = 1, x = 1, v = 0, weight = 1)
    ps = ParticleSet{1,Float64}(1; q, m = 1)
    ps.x[1][1], ps.v[1][1], ps.weight[1] = x, v, weight
    return ps
end
@testset "Invalid models" begin
    line(; options...) =
        () -> YeeColdElectronFluid(
            grid(Float64, (4,), (1,), (:periodic,));
            ion_charge = ones(4),
            electron_mass = 1,
            options...,
        )
    walls = grid(Float64, (4,), (1,), (:pec,))
    cloud = (; ion_shape = YeeTriangularCloud(1.0))
    ion(; changes...) = line(; cloud..., mobile_ions = [changed_ion(; changes...)])
    gas(; options...) = line(; GAS..., options...)
    tensor(; options...) = line(; TENSOR..., options...)
    aligned(; changes...) = gas(; conducting((; ALIGNED..., changes...))...)
    tiny = big(2.0)^-2000
    check_inputs(
        "must be periodic" =>
            () -> YeeColdElectronFluid(walls; ion_charge = [1], electron_mass = 1),
        "one entry per Yee node" => line(ion_charge = ones(3)),
        "ion charge must be finite and nonnegative" => line(ion_charge = [1, 1, 1, -1]),
        "nonzero fixed ion charge" => line(ion_charge = [1, 1, 1, tiny]),
        "electron mass must be finite and positive" => line(electron_mass = 0),
        "finite and strictly negative" => line(electron_charge = 0),
        "c must be finite and positive" => line(c = 0),
        "mean longitudinal E must be finite" => line(mean_electric_x = NaN),
        "coefficient must be finite and non-negative" => line(pressure_coefficient = -1),
        "nonzero electron pressure" => line(pressure_coefficient = tiny),
        "either barotropic or adiabatic" => gas(pressure_coefficient = 1),
        "representably greater than one" => line(adiabatic_index = 1 + tiny),
        "finite and nonnegative" => gas(electron_conductivity = -1),
        "conductivity must be representable" => gas(electron_conductivity = tiny),
        "requires adiabatic or ten-moment" => line(electron_conductivity = 1),
        "cap requires ten-moment conduction" => tensor(electron_heat_flux_cap = 1),
        "cap must be finite and positive" => tensor(; conducting(1; electron_heat_flux_cap = 0)...),
        "limit applies to scalar heat" => tensor(electron_heat_flux_limit = 1),
        "requires adiabatic electrons with" => gas(electron_heat_flux_limit = 1),
        "limit must be finite and positive" =>
            gas(; conducting(1; electron_heat_flux_limit = 0)...),
        "their own tensor pressure law" => tensor(; GAS...),
        "requires ten_moment=true" => line(electron_isotropization_rate = 1),
        "requires ten_moment=true" => line(electron_gyrotropization_rate = LOCAL),
        "rate must be finite and nonnegative" => tensor(electron_isotropization_rate = -1),
        "must be representable" => tensor(electron_gyrotropization_rate = tiny),
        "needs coefficient and optional" => tensor(; isotropic((; maximum_rate = 1))...),
        "parameters must be real" => tensor(; gyrotropic((; coefficient = "1"))...),
        "needs parallel, perpendicular" => gas(electron_conductivity = (; parallel = 1)),
        "conductivities must be real" => aligned(parallel = "1"),
        "cannot exceed the parallel" => aligned(perpendicular = 2),
        "magnetic_scale must be finite" => aligned(magnetic_scale = 0),
        "reference_temperature must be finite" => aligned(reference_temperature = -1),
        "ion_shape requires mobile_ions" => line(; cloud...),
        "nonempty vector of ion" => line(; cloud..., mobile_ions = []),
        "explicit YeeTriangularCloud" => line(mobile_ions = ions(Float64)),
        "grid-precision ordinary Vector" => line(; cloud..., mobile_ions = ions(Float32)),
        "ion charge must be positive" => ion(q = -1),
        "half-open periodic box" => ion(x = 4),
        "weights must be finite and nonnegative" => ion(weight = -1),
        "velocity component" => ion(v = NaN),
        "requires ten_moment=true" => () -> yee_electron_pressure_tensor(start()),
        "no mobile ion populations" => () -> yee_fluid_ions(start()),
    )
end

@testset "Invalid states and steps" begin
    function refused(message, change!, dt = DT; laws...)
        model = start(; laws...)
        change!(model)
        check() = contents(model.density, model.momentum, model.fields, model.time[], model.step[])
        before = check()
        @test_throws message dt === nothing ? init!(model) : step!(model, dt)
        @test isempty(differences(check(), before))
    end
    same(model) = nothing
    function rush(speeds...)
        return function (model)
            model.momentum[1] .= MASS .* model.density .* speeds
            init!(model)
        end
    end
    warm(model) = init!((model.internal_energy .= 300; model))
    steep = (; ALIGNED..., parallel = 30)
    tensor(component, value) = model -> yee_electron_pressure_tensor(model)[component][2] = value
    refused("density must be finite and strictly", m -> m.density[1] = 0, nothing)
    refused("momentum must be finite", m -> m.momentum[2][1] = NaN, nothing)
    refused("exact total neutrality", m -> m.density[1] = 2, nothing)
    refused("requires constant longitudinal B", m -> m.fields.B[1][1] = 0, nothing)
    refused("positive and finite at every node", m -> m.internal_energy[1] = 0, nothing; GAS...)
    refused("strictly positive definite", tensor(4, 1), nothing; TENSOR...)
    refused("finite nodal components", tensor(1, Inf), nothing; TENSOR...)

    refused("dt must be finite and positive", same, 0)
    refused("rest limit", same, 1 / 2)
    refused("history differ", m -> m.momentum[1][1] = 0)
    refused("internal energy differs", m -> m.internal_energy[1] = 2; GAS...)
    refused("donor transport requires", rush(6.5, 6.5, 6.5, 6.5, 6.5))
    refused("face mixing exhausts", rush(-5.5, 5.5, 5.5, 5.5, 5.5))
    refused("pressure transport requires", rush(5, 5, 5, 5, 5); GAS...)
    refused("ten-moment transport requires", rush(5, 5, 5, 5, 5); TENSOR...)
    refused("acoustic rest limit", warm; GAS...)
    refused("electron conduction requires", same; GAS..., electron_conductivity = 4)
    refused("exceeds its diffusion bound", same; GAS..., conducting(steep)...)
    refused("tensor heat requires", same; TENSOR..., electron_conductivity = 9)
    refused("tensor heat exceeds", same; TENSOR..., conducting(steep)...)

    stepped = start()
    step!(stepped, DT)
    @test_throws "fixed after the first accepted step" step!(stepped, DT / 2)
    stepped.time[] = 2DT
    before = contents(H._checkpoint_state(stepped))
    @test_throws "clock differs from its fixed-step" diagnose(stepped)
    @test_throws "clock differs from its fixed-step" step!(stepped, DT)
    @test isempty(differences(contents(H._checkpoint_state(stepped)), before))
    fresh = YeeColdElectronFluid(stepped.g; ion_charge = ones(5), electron_mass = 1)
    @test_throws "initialize the cold-electron fluid first" step!(fresh, DT)
end
