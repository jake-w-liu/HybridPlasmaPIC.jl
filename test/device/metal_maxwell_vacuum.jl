# Waves in vacuum on an Apple GPU. A second program in rational numbers gives the fields.
using HybridPlasmaPIC, Test, Main.TestSupport
include("support/metal.jl")
include("../fields/support/yee_layers.jl")

const C, DT = 3 / 2, 1 / 4
# Each value results from fewer than twenty operations with rounding.
const ROUNDING = 16eps(Float32)
const CELLS, RATES = ((2, 3),), ((1, 5 / 2),)
const LAYER = (cells = CELLS, peak_rate = RATES)
const PERIODIC, CLOSED = map(b -> grid(Float32, (8,), (3 / 4,), (b,)), (:periodic, :pec))
diagnose(st) = metal_maxwell_vacuum_host_diagnostics(st)

"Fields of all components with alternating signs. The components along x are zero."
function seeds(g)
    fields = MaxwellVacuum(g; c = C).fields
    fill_fields!(fields, 1, 1 / 2, g)
    foreach(a -> fill!(a, 0), (fields.E[1], fields.B[1]))
    return fields.E, fields.B
end
vacuum(g; dt = DT, options...) =
    let (E, B) = seeds(g)
        metal_maxwell_vacuum(g; dt, c = C, E = E[2:3], B = map(private, B[2:3]), options...)
    end
"A current at the nodes that ends at the walls."
function current(g, step)
    a = [i in (1, g.n[1] + 1) ? 0 : (-1)^i * (i + step) / 32 for i = 1:g.n[1]+1]
    return (Float32.(a), Float32.(a .^ 2))
end
drive!(st) = step!(st; current_impulse = map(private, current(CLOSED, st.step)))
error_of(fields, exact) = maximum(maximum(abs, Array(a) .- b) for (a, b) in zip(fields, exact[2:3]))

"Fields after the absorption during half a step, exact for the mean of both ends."
function damp(g, F, electric, profile)
    return ntuple(3) do c
        map(CartesianIndices(F[c])) do I
            z = depths(g, CELLS, place(electric, c, I), 1)
            r = Q(DT) / 4 * sum(Q.(RATES[1]) .* z .^ (profile == :cubic ? 3 : 2))
            Q(F[c][I]) * (1 - r) / (1 + r)
        end
    end
end

@testset "Three steps, layer = $profile, current = $driven" for (g, profile, driven) in (
    (PERIODIC, nothing, false),
    (CLOSED, nothing, false),
    (CLOSED, :quadratic, false),
    (CLOSED, :cubic, true),
)
    layer = profile === nothing ? nothing : (; LAYER..., profile)
    st = vacuum(g; conductive_layer = layer, prescribed_current = driven)
    E, B = seeds(g)
    start = diagnose(st)
    @test maxwell_cfl(st) ≈ 3 / 4 / C rtol = ROUNDING
    damped(F, electric) = profile === nothing ? F : damp(g, F, electric, profile)
    model, work = (; g, c = C), Q(0)
    for step = 1:3
        impulse = driven ? (zero(E[1]), current(g, step - 1)...) : zero.(E)
        driven ? drive!(st) : step!(st)
        old = damped(E, true)
        middle, half = leapfrog(g, old, damped(B, false), C, DT, impulse)
        work += driven ? sum(c -> Q(3 // 8) * sum(Q.(impulse[c]) .* (old[c] .+ middle[c])), 2:3) : 0
        E, B = damped(middle, true), damped(half, false)
        @test error_of(st.fields.E, E) <= ROUNDING
        @test error_of(st.fields.B, B) <= ROUNDING
    end
    r = diagnose(st)
    @test (r.step, r.time) == (3, 3DT)
    @test r.total_energy ≈ energy(model, E, B) rtol = ROUNDING
    @test r.electric_energy + r.magnetic_energy == r.total_energy
    if profile === nothing
        @test r.modified_energy ≈ start.modified_energy rtol = ROUNDING
    else
        ledger = r.conductive_layer
        @test ledger.current_energy == r.total_energy
        @test all(>(0), ledger.last_losses)
        @test ledger.total_source_work ≈ work atol = ROUNDING
        @test ledger.current_energy + ledger.total_loss + ledger.total_source_work -
              ledger.initial_energy == ledger.total_vacuum_defect
    end
end

const DAMAGES = [
    "record inventory differs" => saved -> Base.structdiff(saved, (; phase = 0)),
    "family, schema or phase" => saved -> (; saved..., schema = 9),
    "configuration differs" => saved -> (; saved..., configuration = (; n = 8)),
    "clock differs" => saved -> (; saved..., time = 2saved.time),
]
opposite(fields) = (; E = map(-, fields.E), B = fields.B)
const DAMAGED_LAYER =
    ["closing fields on replay" => saved -> (; saved..., fields = opposite(saved.fields))]
@testset "Restart, $name" for (name, g, options, advance!, refused) in (
    ("periodic", PERIODIC, (;), step!, DAMAGES),
    ("walls", CLOSED, (;), step!, []),
    ("layer", CLOSED, (; conductive_layer = LAYER), step!, DAMAGED_LAYER),
    ("current", CLOSED, (; conductive_layer = LAYER, prescribed_current = true), drive!, []),
)
    check_restart(() -> vacuum(g; options...), advance!; refused)
end

@testset "Refused input" begin
    build(g = CLOSED; options...) = () -> vacuum(g; options...)
    nodes = Float32.(1:9)
    check_inputs(
        "one-dimensional Float32 Yee grid" =>
            () -> metal_maxwell_vacuum(YeeGrid((4,), (1.0,)); dt = 1 / 8),
        "strictly below the Yee CFL bound" => build(dt = 3 / 4),
        "dt must be finite" => build(dt = NaN),
        "requires stationary PEC" => build(PERIODIC; conductive_layer = LAYER),
        "requires cells and peak_rate" => build(conductive_layer = (; cells = CELLS)),
        "requires an active PEC layer" => build(prescribed_current = true),
        "requires two ordinary CPU or private" =>
            () -> metal_maxwell_vacuum(CLOSED; dt = DT, E = (nodes,)),
        "initial fields exceeds" => () -> metal_maxwell_vacuum(CLOSED; dt = DT, E = (nodes, nodes)),
        "physical data exceed" =>
            () -> metal_maxwell_vacuum(CLOSED; dt = DT, E = (nodes .* NaN32, nodes)),
    )
    # The difference of two neighbors is beyond the range.
    steep = Float32.((-1) .^ (1:8) .* 2.0^127)
    st = metal_maxwell_vacuum(PERIODIC; dt = DT, c = C, B = (steep, nodes[1:8]))
    check_rejected(() -> step!(st), "Yee stages exceeds", st)
end

@testset "A refused step changes nothing" begin
    plain = vacuum(PERIODIC)
    driven = vacuum(CLOSED; conductive_layer = LAYER, prescribed_current = true)
    drive!(driven)
    saved = metal_maxwell_vacuum_host_snapshot(driven)
    driven.time = nextfloat(saved.time)
    @test_throws "fixed step history" drive!(driven)
    @test (driven.step, driven.time) == (1, nextfloat(saved.time))
    driven.time = saved.time
    @test isequal(metal_maxwell_vacuum_host_snapshot(driven), saved)
    @test drive!(driven) === driven
    impulse = map(private, current(CLOSED, 0))
    for (message, st, operation) in (
        ("requires its fixed timestep", plain, () -> step!(plain, DT / 2)),
        ("requires prescribed_current=true", plain, () -> step!(plain; current_impulse = impulse)),
        (
            "two private Metal Float32 nodal vectors",
            driven,
            () -> step!(driven; current_impulse = current(CLOSED, 0)),
        ),
        (
            "aliases owned device storage",
            driven,
            () -> step!(driven; current_impulse = (impulse[1], driven.fields.E[1])),
        ),
        (
            "including PEC endpoints",
            driven,
            () -> step!(driven; current_impulse = (private(ones(Float32, 9)), impulse[2])),
        ),
    )
        check_rejected(operation, message, st)
    end
end
