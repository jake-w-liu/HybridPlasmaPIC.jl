# Fields between perfectly matched layers, whose slopes have a memory.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../fields/support/yee_layers.jl")
include("support/saved_states.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const LINE = (; T = Float32, grid = ((5,), (0.75,), (:pec,)), cells = ((2, 1),), rate = ((2, 3),))
const PLANE = (;
    T = Float64,
    grid = ((4, 5), (0.75, 1.5), (:periodic, :pec)),
    cells = ((0, 0), (2, 1)),
    rate = ((0, 0), (3, 1)),
)
const BOX = (;
    T = Float64,
    grid = GRIDS[5],
    cells = ((2, 0), (0, 0), (1, 2)),
    rate = ((3, 0), (0, 0), (1, 2)),
)
stretched(case) = (;
    case...,
    kappa = map(pair -> ifelse.(pair .> 0, (3, 2), 1), case.cells),
    alpha = map(pair -> ifelse.(pair .> 0, (0.5, 0.25), 0), case.cells),
)
# The number of the saved state tells the kind of layer.
const CASES = (
    1 => (; PLANE..., profile = :cubic),
    1 => BOX,
    2 => stretched(BOX),
    2 => (; stretched(PLANE)..., alpha = nothing),
    3 => (; LINE..., current = true),
    4 => (; stretched(LINE)..., T = Float64, current = true),
)

function start(case; electric = 1, magnetic = 1)
    options = (; kappa = nothing, alpha = nothing, current = false, profile = :quadratic, case...)
    g = grid(case.T, case.grid...)
    model = MaxwellVacuum(g; c = 1.25)
    fill_fields!(model.fields, electric, magnetic, g)
    return init!(
        YeePML(
            model;
            dt = case.T(0.5) * maxwell_cfl(model),
            cells = case.cells,
            peak_rate = case.rate,
            profile = options.profile,
            kappa_peak = options.kappa,
            alpha_peak = options.alpha,
            prescribed_current = options.current,
        ),
    )
end

"Rate, stretch and shift of the layers at a place."
function stretch(pml, s, d)
    (; cells, peak_rate, kappa_peak, alpha_peak, profile) = pml
    depth = depths(pml.inner.g, cells, s, d)
    power = profile === :cubic ? 3 : 2
    rate = sum(Q.(peak_rate[d]) .* depth .^ power)
    kappa = 1 + sum((Q.(kappa_peak[d]) .- 1) .* depth .^ power)
    alpha = sum(ifelse.(depth .> 0, Q.(alpha_peak[d]) .* (1 .- depth), 0))
    return rate, kappa, alpha
end

# A stage of length `h`. The memory p of a slope X obeys p' = -(r/k + a) p - r/k² X, and the
# field changes by the mean of X/k + p. The trapezoidal rule gives the new memory.
function stage(pml, old, source, memory, electric, h, impulse)
    (; g, c) = pml.inner
    T, factor = typeof(pml.dt), electric ? Q(c)^2 : Q(-1)
    new, next, exchange = map(copy, old), deepcopy(memory), Q(0)
    for component = 1:3, I in CartesianIndices(old[component])
        s, before = place(electric, component, I), Q(old[component][I])
        change, stored = Q(0), Q(0)
        for (slot, sign) in ((1, 1), (2, -1))
            d = mod1(component + slot, 3)
            d <= length(g.n) || continue
            X = slope(source, g, !electric, mod1(component + 3 - slot, 3), s, d)
            rate, kappa, alpha = stretch(pml, s, d)
            p = isnothing(memory[component][slot]) ? Q(0) : Q(memory[component][slot][I])
            a, b = h * (rate / kappa + alpha) / 2, h * rate / kappa^2
            q = ((1 - a) * p - b * X) / (1 + a)
            change += sign * (X / kappa + (p + q) / 2)
            isnothing(memory[component][slot]) || (next[component][slot][I] = T(q))
            stored += sign * (X / kappa - X + (p + Q(T(q))) / 2)
        end
        new[component][I] = T(before + factor * h * change - Q(impulse[component][I]))
        mean = (before + Q(new[component][I])) / 2
        exchange += (electric ? -1 : 1) * Q(c)^2 * h * mean * stored
    end
    return new, next, exchange * prod(Q, g.dx)
end

norms(memory) = sum(a -> isnothing(a) ? Q(0) : sum(abs2, Q.(a)), Iterators.flatten(memory))

@testset "Steps of $(case.T) numbers, schema $schema" for (schema, case) in CASES
    pml = start(case)
    model, g, h = pml.inner, pml.inner.g, Q(pml.dt)
    @test H._checkpoint_state(pml).schema_version == schema
    @test maxwell_cfl(pml) == maxwell_cfl(model)
    memory = deepcopy(pml._memory)
    none = map(zero, model.fields.E)
    initial = opening = energy(model, model.fields.E, model.fields.B)
    exchanges, defects, works = Q(0), Q(0), Q(0)
    for k = 1:3
        E, B = deepcopy(model.fields.E), deepcopy(model.fields.B)
        # The second step has no current.
        driven = pml.prescribed_current && k != 2
        impulse = driven ? (none[1], reverse(E[2]) ./ 8, E[3] ./ 4) : none
        half, half_memory, x1 = stage(pml, B, E, memory.B, false, h / 2, map(zero, B))
        E1, electric_memory, x2 = stage(pml, E, half, memory.E, true, h, impulse)
        B1, magnetic_memory, x3 = stage(pml, half, E1, half_memory, false, h / 2, map(zero, B))
        memory = (E = electric_memory, B = magnetic_memory)

        driven ? step_maxwell!(pml, pml.dt, impulse) : step_maxwell!(pml, pml.dt)
        @test (model.fields.E, model.fields.B) == (E1, B1)
        @test isempty(differences(contents(pml._memory.E), contents(memory.E)))
        @test isempty(differences(contents(pml._memory.B), contents(memory.B)))
        d = pml_diagnostics(pml)
        exchange, done, closing = x1 + x2 + x3, work(g, E, E1, impulse), energy(model, E1, B1)
        defect = closing - opening + exchange + done
        exchanges, defects, works = exchanges + exchange, defects + defect, works + done
        @test (d.step, d.initial_energy, d.field_energy_exact) == (k, initial, closing)
        @test (d.last_exchange, d.total_exchange) == (exchange, exchanges)
        @test (d.last_field_defect, d.total_field_defect) == (defect, defects)
        @test iszero(d.bookkeeping_residual)
        @test d.electric_memory_square_sum == norms(memory.E)
        @test d.magnetic_memory_square_sum == norms(memory.B)
        pml.prescribed_current && @test (d.last_source_work, d.total_source_work) == (done, works)
        opening = closing
    end
    for f in (em_field_energy, yee_poynting, yee_poynting_flux)
        @test f(pml) == f(model)
    end
end

@testset "Fields near the limits of the numbers are rounded correctly" begin
    for size in (2.0^-1060, 2.0^-1000, 2.0^-900, 2.0^900)
        pml = start(stretched(PLANE); electric = size, magnetic = size)
        (; E, B) = deepcopy(pml.inner.fields)
        memory, h = deepcopy(pml._memory), Q(pml.dt)
        half, half_memory, _ = stage(pml, B, E, memory.B, false, h / 2, map(zero, B))
        E1, _, _ = stage(pml, E, half, memory.E, true, h, map(zero, E))
        B1, _, _ = stage(pml, half, E1, half_memory, false, h / 2, map(zero, B))
        step_maxwell!(pml, pml.dt)
        @test (pml.inner.fields.E, pml.inner.fields.B) == (E1, B1)
    end
end

@testset "Sums halfway between two numbers go to the even one, $T" for T in (Float32, Float64)
    # A step of half a cell multiplies the slopes of the vacuum by 1/2 and 1/4.
    g = grid(T, (12, 8), (1, 1), (:pec, :periodic))
    model = MaxwellVacuum(g; c = 1)
    fill_fields!(model.fields, 1, 1, g)
    pml = init!(YeePML(model; dt = 1 / 2, cells = ((0, 3), (0, 0)), peak_rate = ((0, 1), (0, 0))))
    (; E, B) = deepcopy(model.fields)
    memory, none = deepcopy(pml._memory), map(zero, E)
    half, half_memory, _ = stage(pml, B, E, memory.B, false, Q(1 // 4), map(zero, B))
    E1, _, _ = stage(pml, E, half, memory.E, true, Q(1 // 2), none)
    B1, _, _ = stage(pml, half, E1, half_memory, false, Q(1 // 4), map(zero, B))
    # E1 changes by the slope of B3 along the second axis.
    ties = count(CartesianIndices(E[1])) do I
        change = slope(half, g, false, 3, place(true, 1, I), 2) / 2
        exact = Q(E[1][I]) + change
        abs(exact - Q(T(exact))) == Q(eps(T(exact))) / 2
    end
    @test ties > 0
    step_maxwell!(pml, pml.dt)
    @test (model.fields.E, model.fields.B) == (E1, B1)
end

@testset "A layer returns almost nothing of a wave, and without layers nothing is lost" begin
    layer(rate) =
        model ->
            YeePML(model; dt = 1 / 128, cells = ((0, rate > 0 ? 16 : 0),), peak_rate = ((0, rate),))
    @test returned(layer(64)) < 1e-3
    @test returned(layer(0)) ≈ 1 rtol = 0.01
end

@testset "A run continues from a file" begin
    function advance!(pml)
        pml.prescribed_current || return step_maxwell!(pml, pml.dt)
        impulse = map(a -> reverse(a) ./ 8, pml.inner.fields.E)
        return step_maxwell!(pml, pml.dt, (zero(impulse[1]), impulse[2], impulse[3]))
    end
    shifted = "PML clock differs" => put(nextfloat, :inner, :time)
    for (_, case) in CASES[[1, 3, 5, 6]]
        check_restart(() -> start(case), advance!; refused = [shifted])
    end
    pml = advance!(start(last(CASES[6])))
    check_damage(
        pml,
        "unsupported fields" => record -> merge(record, (; more = 1)),
        "unsupported PML checkpoint schema" => put(raise, :schema_version),
        "Maxwell vacuum checkpoint c" => put(raise, :inner, :c),
        "checkpoint kappa_peak does not match" => put(raise, :kappa_peak, 1, 1),
        "unsupported memory families" => put(m -> merge(m, (; J = m.E)), :memory),
        "ordinary matching CPU arrays" => put(m -> m[1:2], :memory, :E),
        "directions have no memory" => put(zeros(6), :memory, :E, 1, 1),
        "must match its target" => put(a -> a[1:3], :memory, :E, 2, 2),
        "memories must be finite" => put(a -> a .* NaN, :memory, :B, 3, 1),
        "vanish on constrained PEC planes" => put(a -> a .+ 1, :memory, :E, 2, 2),
        "at zero-rate samples" => put(a -> a .+ 1, :memory, :B, 3, 1),
        "initialized completed boundary" => put(false, :initialized),
        "ledger count must match" => put(raise, :ledger_step),
        "finite exact rational values" => put(1.0, :total_exchange),
        "initial field norm must be nonnegative" => put(-, :initial_energy),
        "first-step PML ledgers" => put(raise, :total_exchange),
        "exact budget ledgers are inconsistent" => put(raise, :initial_energy),
        "advanced PML time must be positive" => put(0.0, :inner, :time),
        "must match its precision" => put(nothing, :current),
        "without an impulse witness must be zero" => put(nothing, :current, :witness),
        "must be transverse" => put(a -> a .+ 1, :current, :witness, :impulse, 1),
        "carry a nonzero transverse impulse" =>
            put(p -> map(zero, p), :current, :witness, :impulse),
        "differs from its electric-stage" => put(p -> p ./ 2, :current, :witness, :impulse, 2),
    )
    fresh = H._checkpoint_state(start(last(CASES[6])))
    for (message, change) in (
        "unadvanced PML clock" => put(raise, :total_field_defect),
        "cannot carry a current witness" =>
            put(H._checkpoint_state(pml).current.witness, :current, :witness),
    )
        @test_throws message H._restore_checkpoint_state!(pml, change(fresh))
    end
    for _ = 1:9
        advance!(pml)
    end
    check_damage(pml, shifted)
end

@testset "Invalid layers and steps are refused" begin
    g = grid(Float64, (4,), (1,), (:pec,))
    build(; model = MaxwellVacuum(g), dt = 0.5, cells = ((2, 0),), peak_rate = ((2, 0),), more...) =
        YeePML(model; dt, cells, peak_rate, more...)
    kappa(value) = build(; kappa_peak = value)
    alpha(value) = build(; alpha_peak = value)
    advanced = step_maxwell!(MaxwellVacuum(g), 0.5)
    free, driven = init!(build()), init!(build(; prescribed_current = true))
    impulse, along = YeeFields(g).E, YeeFields(g).E
    along[1][2] = 1
    plane = MaxwellVacuum(grid(Float64, (4, 4), (1, 1), (:pec, :pec)))
    none = ((0, 0), (0, 0))
    check_inputs(
        "dt must be finite" => () -> build(; dt = 0),
        "must be strictly sub-CFL" => () -> build(; dt = 1, peak_rate = ((1, 0),)),
        "must be strictly below one" => () -> alpha(((2, 0),)),
        "from an unadvanced vacuum" => () -> build(; model = advanced),
        "kappa_peak needs one" => () -> kappa((3, 1)),
        "each alpha_peak must be" => () -> alpha((1,)),
        "kappa_peak values must be real" => () -> kappa(((1im, 1),)),
        "must be finite and at least one" => () -> kappa(((0.5, 1),)),
        "kappa_peak must be finite" => () -> kappa(((NaN, 1),)),
        "require kappa_peak exactly one" => () -> kappa(((3, 2),)),
        "alpha_peak must be finite" => () -> alpha(((-1, 0),)),
        "require a zero alpha_peak" => () -> alpha(((0, 1),)),
        "currents support one spatial dimension" =>
            () -> build(; model = plane, cells = none, peak_rate = none, prescribed_current = true),
        "requires an initialized" => () -> step_maxwell!(build(), 0.5),
        "requires its fixed converted dt" => () -> step_maxwell!(free, 0.25),
        "configured for source-free evolution" => () -> step_maxwell!(free, 0.5, impulse),
        "three current arrays" => () -> step_maxwell!(driven, 0.5, nothing),
        "must be transverse" => () -> step_maxwell!(driven, 0.5, along),
        "must not alias" => () -> step_maxwell!(driven, 0.5, impulse[[1, 2, 2]]),
    )
    check_layer_use(model -> build(; model), pml_diagnostics)
    # The electric stage fails after the magnetic one has changed private fields.
    free.inner.fields.E[2][3] = floatmax()
    free.inner.fields.B[3][2:3] .= (1, -1) .* floatmax()
    init!(free)
    check_rejected(() -> step_maxwell!(free, 0.5), "nonfinite field", free)
end
