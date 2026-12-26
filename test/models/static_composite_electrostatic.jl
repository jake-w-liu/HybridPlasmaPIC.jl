# Electrostatic particles between two isolated plates on a refined interval.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = H._exact_rational
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/saved_states.jl")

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
    deepcopy(MESH),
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

@testset "A restart is exact, and a damaged file is refused" begin
    check_restart(
        model,
        (st, species) -> step!(st, species, 1 / 4);
        refused = [
            "contains unsupported fields" => s -> (; s..., extra = 0),
            "missing required fields: E" => s -> (; (k => s[k] for k in keys(s) if k != :E)...),
            "family/schema/phase" => put(:staggered, :phase),
            "policies must match" => put(3, :configuration, :ratio),
            "ordered species count" => put(species -> species[1:1], :species),
            "require ordinary matching Vectors" => put(E -> E[1:4], :E),
            "particles must use ordinary Vectors" =>
                put(x -> [merge(p, (; weight = view(p.weight, :))) for p in x], :species),
            "arrays must be independent" => put(v -> v[[1, 2, 2]], :species, 1, :v),
            "invalid composite phase or clock" => put(-1.0, :time),
            "integrated-current history" => put(j -> j[1:4], :last_impulse),
            "unadvanced composite clock" => put(0, :step),
            "duration not exceeding time" => put(1.0, :last_dt),
            "static composite clock differs" => put(nextfloat, :time),
            "report or duration" => put(nothing, :last_report),
            "source_work must be a finite exact scalar" => put(1 // 0, :last_report, :source_work),
            "energy report identities" => put(0, :last_report, :source_work),
            "magnitudes must be nonnegative" => put(-1, :last_report, :max_gauss_residual),
            "interface crossing counts" => put([0, 3], :last_report, :interface_crossings),
            "fields must be finite" => put(NaN, :E, 1),
            "right plate does not match" => put(Q(0), :right_plate_charge),
            "declared rounded original-source solve" => put(1.0, :E, 1),
            "residuals do not match current fields" => put(1, :last_report, :max_gauss_residual),
        ],
    )
    # A file names the type and the bits of each parameter.
    @test H._sce_ieee_config(1.5f0) == (Float32, 0x3fc00000)
end

@testset "Invalid input, steps and changes from outside are refused" begin
    st, species = model()
    before = saved_state(st, species)
    @test isempty(differences(saved_state(step!(st, species, 0), species), before))
    # The time step times the plasma frequency must be below 2. No particle may reach a plate in
    # the strongest possible field of 1/2 + 1 + 2. In this field, the light ion moves by
    # 3h + 7h²/4, which is less than its distance of 7/2 up to a step of 0.797.
    for (message, h) in (
        "finite and nonnegative" => -1,
        "must not round to zero" => 1 // big(10)^400,
        "zero-field rest-mode bound" => 2,
        "physical-wall exclusion tube" => 0.8,
    )
        check_rejected(() -> step!(st, species, h), message, st, species)
    end
    saved = H._checkpoint_state(st, species)
    @test (saved.integrator, saved.schema_version) == (:static_composite_es, 1)
    for operation in (
        () -> step!(st, species, 1 / 4),
        () -> init!(st, species),
        () -> H._restore_checkpoint_state!(st, species, saved),
    )
        flushed() = without_subnormals(operation)
        check_rejected(flushed, "nearest rounding and gradual underflow", st, species)
    end
    step!(st, species, 3 / 4)
    check_rejected(() -> step!(st, species, 1 / 8), "fixed after first success", st, species)
    for live in ((; st.E), (; last_report = st.last_report[]))
        record = merge(H._checkpoint_state(st, species), live)
        check_rejected("detached from live/private storage", st, species) do
            H._restore_checkpoint_state!(st, species, record)
        end
    end
    check_stale_particles(st, species)
    push!(st.E, 0)
    @test_throws "field/history sizes changed" H._restore_checkpoint_state!(st, species, saved)
    # Half of the smallest number is no floating-point number, but a step can still use it.
    st, none = model([ParticleSet{1,Float64}(0)])
    step!(st, none, nextfloat(0.0))
    @test (st.time[], st.step[]) == (nextfloat(0.0), 1)

    share!(species) = species[1].v = species[1].v[[1, 2, 2]]
    for (message, change!) in (
        "species count is constructor-bound" => (st, species) -> pop!(species),
        "order/identity changed" => (st, species) -> species[1] = deepcopy(species[1]),
        "component identity changed" => (st, species) -> species[1].weight = [1.0],
        "particle count changed" =>
            (st, species) -> foreach(a -> push!(a, a[1]), H._sce_particle_arrays(species[1])),
        "sources/provenance changed" => (st, species) -> species[1].weight[1] = 2,
        "storage must be independent" => (st, species) -> share!(species),
        "storage must be independent" => (st, _) -> share!(st._binding[].candidates),
        "hierarchy widths cache changed" => (st, _) -> st.mesh.widths[1] = 1,
        "field/history sizes changed" => (st, _) -> push!(st.E, 0),
        "composite binding storage changed" => (st, _) -> pop!(st._binding[].counts),
        "ownership-bin storage changed" => (st, _) -> pop!(st._binding[].bins.species),
        "component binding storage changed" => (st, _) -> st._binding[].components[1] = (),
        "invalid composite ownership offsets" => (st, _) -> st._binding[].bins.offsets[2] = 0,
        "unadvanced composite clock/current/report" => (st, _) -> st.last_dt[] = 1 / 4,
    )
        st, species = model()
        change!(st, species)
        @test_throws message step!(st, species, 1 / 4)
        @test_throws message H._checkpoint_state(st, species)
    end
    st, species = model()
    species[1].weight[1] = 2
    @test_throws "changed; call init!" composite_electrostatic_diagnostics(st, species)
    @test_throws "changed; call init!" patch_electric_field(st, 1)
    species[1].q = 2
    @test_throws "original q/m are constructor-bound" init!(st, species)
    refuse(change!; options...) = () -> (s = pair(); change!(s); build(s; options...))
    solve(change!) = () -> (s = pair(); change!(s); model(s))
    # The field of 5e299 adds 2.5e292 to the largest speed, whose last place is worth 2e292.
    fast = pair()
    fast[1].q, fast[1].weight[1], fast[1].v[1][1] = 1e303, 1e-3, floatmax()
    check_inputs(
        "call init! before" => () -> step!(build(pair()), pair(), 1 / 4),
        "ordinary Vector particles" => () -> build([ParticleSet{1,Float32}(0)]),
        "offset arrays are not supported" =>
            () -> H._sce_population_storage(view(pair(), Base.IdentityUnitRange(2:2)), Float64),
        "background_charge must be finite" => refuse(identity; background_charge = NaN),
        "weights must be finite and nonnegative" => refuse(s -> s[1].weight[1] = -1),
        "positions and velocities must be finite" => refuse(s -> s[1].v[1][1] = NaN),
        "stored-zero transverse velocities" => refuse(s -> s[1].v[2][1] = 1),
        "strictly inside (0,L)" => refuse(s -> s[1].x[1][1] = 8),
        "electric field materialization" => solve(s -> (s[1].q = 1e200; s[1].weight[1] = 1e200)),
        "potential materialization" => solve(s -> s[1].weight[1] = 1e308),
        "kick must round finite" => () -> step!(model(fast)..., 1e-310),
    )
end
