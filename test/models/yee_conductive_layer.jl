# Fields between layers with an electric and a magnetic conductivity.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../fields/support/yee_layers.jl")
include("support/saved_states.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

layers(T, cells, rates) = (; cells, peak_rate = map(pair -> T.(pair), rates))
const CASES = (
    (; T = Float32, grid = GRIDS[1], profile = :cubic, layers(Float32, ((1, 1),), ((2, 3),))...),
    (;
        T = Float64,
        grid = GRIDS[4],
        profile = :quadratic,
        layers(Float64, ((0, 0), (1, 1)), ((0, 0), (3, 1)))...,
    ),
    (;
        T = Float64,
        grid = GRIDS[5],
        profile = :quadratic,
        layers(Float64, ((2, 0), (0, 0), (1, 2)), ((3, 0), (0, 0), (1, 2)))...,
    ),
)

function start(case; face_accounting = true)
    g = grid(case.T, case.grid...)
    model = MaxwellVacuum(g; c = 1.25)
    fill_fields!(model.fields, 1, 1, g)
    (; cells, peak_rate, profile) = case
    dt = case.T(0.75) * maxwell_cfl(model)
    return init!(YeeConductiveLayer(model; dt, cells, peak_rate, profile, face_accounting))
end

"Damp fields over half a step. Return them and the energy that each face takes."
function damped(layer, E, B)
    (; g, c), (; dt, cells, peak_rate, profile) = layer.inner, layer
    T, D, power = typeof(dt), length(g.n), profile === :cubic ? 3 : 2
    taken = zeros(Q, 2, D)
    results = map(((true, E), (false, B))) do (electric, F)
        ntuple(3) do component
            a = F[component]
            map(CartesianIndices(a)) do I
                s = place(electric, component, I)
                rates =
                    [Q(peak_rate[d][k]) * depths(g, cells, s, d)[k]^power for k = 1:2, d = 1:D]
                total = sum(rates)
                iszero(total) && return a[I]
                decay = Q(dt) * total / 4
                b = T(Q(a[I]) * (1 - decay) / (1 + decay))
                weight = prod(Q, g.dx) / 2 * (electric ? 1 : Q(c)^2)
                # Each axis takes a stored share below its fraction, and the last one the rest.
                shares, final = zero(rates), findlast(!iszero, rates)
                for k in findall(!iszero, rates)
                    shares[k] = k == final ? 1 - sum(shares) : prevfloat(Float64(rates[k] / total))
                end
                taken .+= weight .* (Q(a[I])^2 - Q(b)^2) .* shares
                return b
            end
        end
    end
    return results..., taken
end

@testset "A step of $(case.T) numbers in $(length(case.cells)) dimensions" for case in CASES
    layer = start(case)
    model, g = layer.inner, layer.inner.g
    @test maxwell_cfl(layer) == maxwell_cfl(model)
    initial = opening = energy(model, model.fields.E, model.fields.B)
    faces, defects, works = zeros(Q, 2, length(g.n)), Q(0), Q(0)
    current(k) = length(g.n) == 1 && k == 2 ? map(a -> reverse(a) ./ 8, model.fields.E) : nothing
    for k = 1:2
        impulse = current(k)
        E, B, first_loss = damped(layer, deepcopy(model.fields.E), deepcopy(model.fields.B))
        # The step between the two halves of the damping is that of the vacuum.
        middle = MaxwellVacuum(g; c = model.c)
        foreach(copyto!, (middle.fields.E..., middle.fields.B...), (E..., B...))
        isnothing(impulse) ? step_maxwell!(middle, layer.dt) :
        step_maxwell!(middle, layer.dt, impulse)
        E1, B1 = middle.fields.E, middle.fields.B
        done = isnothing(impulse) ? Q(0) : work(g, E, E1, impulse)
        defect = energy(model, E1, B1) - energy(model, E, B) + done
        E2, B2, second_loss = damped(layer, E1, B1)

        isnothing(impulse) ? step_maxwell!(layer, layer.dt) :
        step_maxwell!(layer, layer.dt, impulse)
        @test (model.fields.E, model.fields.B) == (E2, B2)
        loss = first_loss + second_loss
        faces, defects, works = faces + loss, defects + defect, works + done
        d = absorber_diagnostics(layer)
        @test (d.step, d.time) == (k, k * layer.dt)
        closing = energy(model, E2, B2)
        @test (d.initial_energy, d.field_energy_exact) == (initial, closing)
        @test opening - closing == sum(loss) + done - defect
        @test (d.last_loss, d.last_source_work, d.last_field_defect) == (sum(loss), done, defect)
        @test (d.total_loss, d.total_source_work) == (sum(faces), works)
        @test d.total_field_defect == defects && iszero(d.bookkeeping_residual)
        @test stack(d.last_face_loss) == loss && stack(d.total_face_loss) == faces
        opening = closing
    end
    for f in (em_field_energy, yee_poynting, yee_poynting_flux)
        @test f(layer) == f(model)
    end
    @test absorber_diagnostics(layer).field_energy == em_field_energy(model)
    # Without the ledger of the faces, the fields are the same.
    plain = start(case; face_accounting = false)
    step_maxwell!(plain, plain.dt)
    fresh = start(case)
    step_maxwell!(fresh, fresh.dt)
    @test plain.inner.fields.E == fresh.inner.fields.E && plain.total_loss == fresh.total_loss
    @test !haskey(absorber_diagnostics(plain), :last_face_loss)
end

@testset "A layer absorbs most of a wave, and without layers nothing is lost" begin
    layer(rate) =
        model -> YeeConductiveLayer(
            model;
            dt = 1 / 128,
            cells = ((0, rate > 0 ? 16 : 0),),
            peak_rate = ((0, rate),),
        )
    @test returned(layer(32)) < 0.02
    @test returned(layer(0)) ≈ 1 rtol = 0.01
end

@testset "A run continues from a file" begin
    advance!(layer) = step_maxwell!(layer, layer.dt)
    shifted = "conductive layer clock differs" => put(nextfloat, :inner, :time)
    for face_accounting in (true, false)
        check_restart(() -> start(CASES[2]; face_accounting), advance!; refused = [shifted])
    end
    layer = advance!(start(CASES[2]))
    plain = start(CASES[2]; face_accounting = false)
    @test layer.last_face_loss[2][1] > 0
    check_damage(
        layer,
        "unsupported fields" => record -> merge(record, (; more = 1)),
        "missing required fields" => _ -> H._checkpoint_state(plain),
        "unsupported conductive layer checkpoint" => put(raise, :schema_version),
        "Maxwell vacuum checkpoint c" => put(raise, :inner, :c),
        "checkpoint dt does not match" => put(x -> x / 2, :dt),
        "must be initialized at a completed boundary" => put(false, :initialized),
        "ledger count must match" => put(raise, :ledger_step),
        "finite exact rational values" => put(1.0, :total_work),
        "losses and initial energy must be nonnegative" => put(-, :last_loss),
        "first-step layer ledgers" => put(raise, :total_loss),
        "field and budget ledgers are inconsistent" => put(raise, :initial_energy),
        "advanced layer time must be positive" => put(0.0, :inner, :time),
        "unsupported conductive layer face loss policy" => put(:other, :face_loss_policy),
        "require two exact losses per axis" => put(faces -> faces[1:1], :total_face_loss),
        "losses must be finite and nonnegative" => put(-, :last_face_loss, 2, 1),
        "disabled conductive layer face" => put(raise, :total_face_loss, 1, 1),
        "face losses must match their totals" => put(raise, :total_face_loss, 2, 1),
        "do not sum to the field damping loss" =>
            put(raise, :last_face_loss, 2, 1) ∘ put(raise, :total_face_loss, 2, 1),
    )
    fresh = H._checkpoint_state(start(CASES[2]))
    @test_throws "unadvanced layer clock" begin
        H._restore_checkpoint_state!(layer, put(raise, :total_defect)(fresh))
    end
    for _ = 1:9
        advance!(layer)
    end
    check_damage(layer, shifted)
end

@testset "Invalid layers and steps are refused" begin
    g = grid(Float64, (4,), (1,), (:pec,))
    build(; model = MaxwellVacuum(g), dt = 0.5, cells = ((1, 2),), peak_rate = ((2, 1),), more...) =
        YeeConductiveLayer(model; dt, cells, peak_rate, more...)
    periodic = MaxwellVacuum(grid(Float64, (4,), (1,), (:periodic,)))
    advanced = step_maxwell!(MaxwellVacuum(g), 0.5)
    plane = start(CASES[2])
    layer = init!(build())
    other = deepcopy(layer.inner.fields.E)
    check_inputs(
        "dt must be finite" => () -> build(; dt = 0),
        "must be strictly sub-CFL" => () -> build(; dt = 1),
        "must be :quadratic or :cubic" => () -> build(; profile = :linear),
        "need one (lower,upper) pair per axis" => () -> build(; cells = (1, 2)),
        "need one (lower,upper) pair per axis" => () -> build(; peak_rate = [(2, 1)]),
        "each layer thickness" => () -> build(; cells = (1,)),
        "nonnegative integers smaller" => () -> build(; cells = ((4, 0),)),
        "nonnegative integers smaller" => () -> build(; cells = ((true, 0),)),
        "retain at least one interior cell" => () -> build(; cells = ((2, 2),)),
        "each peak_rate must be" => () -> build(; peak_rate = (1,)),
        "must be real values" => () -> build(; peak_rate = ((1im, 1),)),
        "disabled faces require zero rate" => () -> build(; cells = ((0, 1),)),
        "disabled faces require zero rate" => () -> build(; peak_rate = ((0, 1),)),
        "periodic axes cannot" => () -> build(; model = periodic),
        "must be strictly below one" => () -> build(; peak_rate = ((8, 1),)),
        "from an unadvanced vacuum" => () -> build(; model = advanced),
        "must be initialized" => () -> step_maxwell!(build(), 0.5),
        "requires its fixed converted dt" => () -> step_maxwell!(layer, 0.25),
        "three current arrays" => () -> step_maxwell!(layer, 0.5, nothing),
        "must not alias" => () -> step_maxwell!(layer, 0.5, (other[1], other[2], other[2])),
        "support one spatial dimension" => () -> step_maxwell!(plane, plane.dt, other),
    )
    check_layer_use(model -> build(; model), absorber_diagnostics)
    # The damped fields are only used when the whole step succeeds.
    layer.inner.fields.E[1][1] = floatmax() / 2
    init!(layer)
    impulse = map(zero, layer.inner.fields.E)
    impulse[1][1] = -floatmax()
    check_rejected(() -> step_maxwell!(layer, 0.5, impulse), "nonfinite field", layer)
end
