# Electrostatic particles between two isolated plates on a refined interval.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = H._exact_rational

# The cells have the widths 2, 1, 1, 2 and 2. The clouds are narrower than every cell.
const MESH = StaticAMRHierarchy1D(4, 8.0, ((1, 2, 2),))
const WIDTHS = [2, 1, 1, 2, 2]

# A unit ion at 7/2 moves with speed 3, and a heavy ion of charge -1 rests at 1.
function pair()
    light, heavy = ParticleSet{1,Float64}(1), ParticleSet{1,Float64}(1; q = -2, m = 4)
    light.x[1][1], light.v[1][1] = 7 / 2, 3
    heavy.x[1][1], heavy.weight[1] = 1, 1 / 2
    return [light, heavy]
end
build(species; background_charge = 1 / 8) = StaticCompositeElectrostaticPIC(
    MESH,
    species;
    shape = YeeTriangularCloud(1 / 8),
    background_charge,
    left_plate_charge = -1 / 2,
)
function model(species = pair(); options...)
    return init!(build(species; options...), species), species
end

# Gauss's law gives the field -1/2 + x/8 plus the charge of all clouds left of x. The model
# holds its mean over each cell, in which a cloud counts with the part of the cell behind it.
function field((ion, heavy))
    upper = cumsum(WIDTHS)
    behind(x) = clamp.((upper .- x) .// WIDTHS, 0, 1)
    return -1 // 2 .+ (upper .- WIDTHS .// 2) ./ 8 .+ behind(ion) .- behind(heavy)
end

@testset "A step is exact when all numbers are binary fractions" begin
    st, species = model()
    x, v, rate, h = [7 // 2, 1 // 1], [3 // 1, 0 // 1], [1, -1 // 2], 1 // 4
    cell(x) = searchsortedlast(MESH.vertices, x)
    before = field(x)
    @test st.E == before && diff(st.phi) == -WIDTHS .* before && st.phi[1] == 0
    step!(st, species, h)
    half = v + h / 2 * rate .* before[cell.(x)]
    moved = x + h * half
    after = field(moved)
    final = half + h / 2 * rate .* after[cell.(moved)]
    @test [p.x[1][1] for p in species] == moved && [p.v[1][1] for p in species] == final
    @test (st.time[], st.step[], st.last_dt[]) == (h, 1, h) && st.E == after
    # Between isolated plates, the current through a cell takes away its field.
    @test st.last_impulse == before - after
    # Field and particles exchange energy. The rest is the error of the scheme.
    kinetic(v) = (v[1]^2 + 2 * v[2]^2) / 2
    stored(E) = sum(WIDTHS .* E .^ 2) / 2
    report = st.last_report[]
    @test report.field_change == stored(after) - stored(before) == -report.source_work
    @test report.kinetic_change == kinetic(final) - kinetic(v)
    @test report.total_energy_defect == report.field_change + report.kinetic_change
    @test (report.field_solve_defect, report.max_gauss_residual) == (0, 0)
    # The light ion has passed the node at 4, where the cell width changes for the second time.
    @test report.interface_crossings == [0, 1] && report.max_constitutive_residual == 0

    result = composite_electrostatic_diagnostics(st, species)
    @test result.total_energy == kinetic(final) + stored(after)
    @test result.nodal_source == [after; 0] - [0; after] && all(iszero, result.gauss_residual)
    @test (result.particle_charge, result.background_charge) == (0, 1)
    @test (result.left_plate_charge, result.right_plate_charge) == (-1 // 2, -1 // 2)
    @test sum(result.volume_nodal_charge) == 1
    @test result.charge_density .* MESH.dual_volumes == result.volume_nodal_charge
    # The coarse patch takes the mean of the two fine cells below its second cell.
    middle = (after[2] + after[3]) / 2
    @test patch_electric_field(st, 1) == [after[1], middle, after[4], after[5]]
    @test patch_electric_field(st, 2) == after[2:3]
    @test_throws BoundsError patch_electric_field(st, 3)
end

# Damaged files: some values replaced, some values of the last report replaced, and one array
# used for two velocity components.
set(; changes...) = state -> merge(state, (; changes...))
function share(state)
    species = copy(state.species)
    species[1] = merge(species[1], (; v = species[1].v[[1, 2, 2]]))
    return merge(state, (; species))
end
function report(; changes...)
    return function (state)
        old, new = state.last_report, values(changes)
        fields = (get(new, name, getfield(old, name)) for name in fieldnames(typeof(old)))
        return merge(state, (; last_report = typeof(old)(fields...)))
    end
end

@testset "A restart is exact, and a damaged file is refused" begin
    check_restart(
        model,
        (st, species) -> step!(st, species, 1 / 4);
        refused = [
            "contains unsupported fields" => set(; extra = 0),
            "family/schema/phase" => set(; phase = :staggered),
            "policies must match" => set(; configuration = (; T = Float64)),
            "ordered species count" => state -> merge(state, (; species = state.species[1:1])),
            "require ordinary matching Vectors" => state -> merge(state, (; E = state.E[1:4])),
            "arrays must be independent" => share,
            "invalid composite phase or clock" => set(; time = -1.0),
            "integrated-current history" => set(; last_impulse = Rational{BigInt}[]),
            "unadvanced composite clock" => set(; step = 0),
            "duration not exceeding time" => set(; last_dt = 1.0),
            "report or duration" => set(; last_report = nothing),
            "source_work must be a finite exact scalar" => report(; source_work = 1 // 0),
            "energy report identities" => report(; source_work = 0),
            "magnitudes must be nonnegative" => report(; max_gauss_residual = -1),
            "interface crossing counts" => report(; interface_crossings = [0, 3]),
            "fields must be finite" => state -> (state.E[1] = NaN; state),
            "right plate does not match" => set(; right_plate_charge = Q(0)),
            "declared rounded original-source solve" => state -> (state.E[1] += 1; state),
            "residuals do not match current fields" => report(; max_gauss_residual = 1),
        ],
    )
end

@testset "Invalid input, steps and changes from outside are refused" begin
    st, species = model()
    before = saved_state(st, species)
    @test isempty(differences(saved_state(step!(st, species, 0), species), before))
    # Bounds: the time step times the plasma frequency is below 2, and no particle comes near
    # a plate.
    for (message, h) in (
        "finite and nonnegative" => -1,
        "must not round to zero" => 1 // big(10)^400,
        "zero-field rest-mode bound" => 2,
        "physical-wall exclusion tube" => 1.25,
    )
        check_rejected(() -> step!(st, species, h), message, st, species)
    end
    step!(st, species, 1 / 4)
    check_rejected(() -> step!(st, species, 1 / 8), "fixed after first success", st, species)
    live = merge(H._checkpoint_state(st, species), (; st.E))
    check_rejected("detached from live/private storage", st, species) do
        H._restore_checkpoint_state!(st, species, live)
    end

    for (message, change!) in (
        "species count is constructor-bound" => (st, species) -> pop!(species),
        "original q/m are constructor-bound" =>
            (st, species) -> (species[1].q = 2; init!(st, species)),
        "order/identity changed" => (st, species) -> species[1] = deepcopy(species[1]),
        "component identity changed" => (st, species) -> species[1].weight = [1.0],
        "particle count changed" =>
            (st, species) -> foreach(a -> push!(a, a[1]), H._sce_particle_arrays(species[1])),
        "sources/provenance changed" => (st, species) -> species[1].weight[1] = 2,
        "storage must be independent" =>
            (st, species) -> species[1].v = species[1].v[[1, 2, 2]],
        "field/history sizes changed" => (st, _) -> push!(st.E, 0),
        "composite binding storage changed" => (st, _) -> pop!(st._binding[].counts),
        "ownership-bin storage changed" => (st, _) -> pop!(st._binding[].bins.species),
        "component binding storage changed" => (st, _) -> st._binding[].components[1] = (),
    )
        st, species = model()
        @test_throws message (change!(st, species); step!(st, species, 1 / 4))
    end
    function refuse(change!; options...)
        species = pair()
        change!(species)
        return () -> model(species; options...)
    end
    check_inputs(
        "call init! before" => () -> step!(build(pair()), pair(), 1 / 4),
        "ordinary Vector particles" => () -> build([ParticleSet{1,Float32}(0)]),
        "background_charge must be finite" => refuse(identity; background_charge = NaN),
        "weights must be finite and nonnegative" => refuse(s -> s[1].weight[1] = -1),
        "positions and velocities must be finite" => refuse(s -> s[1].v[1][1] = NaN),
        "stored-zero transverse velocities" => refuse(s -> s[1].v[2][1] = 1),
        "electric field materialization" => refuse(s -> (s[1].q = 1e200; s[1].weight[1] = 1e200)),
        "potential materialization" => refuse(s -> s[1].weight[1] = 1e308),
    )
end
