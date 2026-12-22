# The electromagnetic model on an Apple GPU, against a second program that integrates the clouds
# along the paths of the particles.
using HybridPlasmaPIC, Test, Main.TestSupport
include("support/clouds.jl")
include("../fields/support/yee.jl")

const N, L, DT, C = 6, 3.0f0, 1 / 16, 2
const DX = L / N
const GRID = grid(Float32, (N,), (DX,), (:periodic,))
const AXIAL, MEAN = 3 / 4, 1 / 8
wave(k) = Float32[k * (-1)^i + i / 8 for i = 1:N]
const SEEDS = (E = (wave(1), wave(2)), B = (wave(1 / 2), wave(1 / 4)))
model_of(species; dt = DT, c = C, options...) =
    metal_yee_em_stepper(GRID, map(resident, species); dt, c, options...)
diagnose(st) = metal_yee_em_host_diagnostics(st)

cross(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])

"A magnetic rotation between two kicks by the electric field, all during half a step."
function kick(shape, p, E, B, h)
    s = p.x / DX
    at_node, at_face = nodes(shape, s, N), faces(shape, s, N)
    sample(weights, F) = sum(weights .* F)
    e = (sample(at_face, E[1]), sample(at_node, E[2]), sample(at_node, E[3]))
    b = (AXIAL, sample(at_face, B[2]), sample(at_face, B[3]))
    a = p.q * h / (4 * p.m)
    t = a .* b
    u = p.v .+ a .* e
    turned = u .+ cross(u .+ cross(u, t), 2 .* t ./ (1 + sum(abs2, t)))
    return merge(p, (; v = turned .+ a .* e))
end

"Mean of the polynomial pieces `f` between two points, by Gauss's rule on each piece."
function mean_on_path(f, a, b)
    a == b && return f(a)
    cuts = sort([a; b; filter(c -> min(a, b) < c < max(a, b), -2:1/2:N+2)])
    return sum(zip(cuts, cuts[2:end])) do (c, d)
        (d - c) / 2 * sum(z -> f((c + d) / 2 + (d - c) / 2 * z), (-1, 1) ./ sqrt(3))
    end / abs(b - a)
end

function impulses(shape, points, h)
    return ntuple(3) do c
        weights = c == 1 ? faces : nodes
        sum(points) do p
            a, b = p.x / DX, (p.x + h * p.v[1]) / DX
            p.q * p.w * h * p.v[c] / DX * mean_on_path(z -> weights(shape, z, N), a, b)
        end
    end
end

function advance(shape, points, E, B, h)
    points = [kick(shape, p, E, B, h) for p in points]
    impulse = impulses(shape, points, h)
    points = [merge(p, (; x = p.x + h * p.v[1])) for p in points]
    next = map(F -> map(a -> Float64.(a), F), leapfrog(GRID, E, B, C, h, impulse))
    return [kick(shape, p, next..., h) for p in points], next..., impulse
end

@testset "Particles and waves, $shape, $subcycles parts" for (shape, subcycles) in (
    (CIC(), 1),
    (TSC(), 1),
    (PCS(), 1),
    (CIC(), 2),
    (TSC(), 2),
    (PCS(), 3),
)
    # Some particles cross a node, a middle or the seam. The last population is empty.
    species = [
        ions((0.05, (-2, 1, 0)), (1.7, (1.5, 0, -3)), (2.93, (3, 0, 1)); q = -1, weight = 3 / 4),
        ions((0.3, (0.5, 0, 0)), (1.45, (3, 1, 1)); q = 2, m = 4, weight = 1 / 2),
        ions(; q = 1),
    ]
    # The parts of a divided step must be exact numbers of the device.
    dt = subcycles == 3 ? 3 / 32 : DT
    st = model_of(
        species;
        shape,
        dt,
        subcycles,
        background_charge = 1 / 8,
        mean_electric_x = MEAN,
        Bx = AXIAL,
        SEEDS...,
    )
    @test maxwell_cfl(st) ≈ DX / C rtol = 1e-6
    points = markers(species)
    rho, Ex = solve(shape, points, N, DX, 1 / 8)
    E = (Ex .+ MEAN, map(a -> Float64.(a), SEEDS.E)...)
    B = (zeros(N), map(a -> Float64.(a), SEEDS.B)...)
    @test error_of(map(Array, st.fields.E), E) <= 1e-6
    for step = 1:3
        before, start = diagnose(st), copy_particles_to_host.(st.species)
        @test step!(st) === st
        work = 0.0
        for _ = 1:subcycles
            old = E
            points, E, B, impulse = advance(shape, points, E, B, dt / subcycles)
            work += DX / 2 * sum(sum(impulse[c] .* (old[c] .+ E[c])) for c = 1:3)
        end
        check_markers(st.species, points, L)
        @test error_of(map(Array, st.fields.E), E) <= 1e-5
        @test error_of(map(Array, st.fields.B), B[2:3]) <= 1e-5
        rho, _ = solve(shape, points, N, DX, 1 / 8)
        @test error_of((Array(st.fields.rho),), (rho,)) <= 1e-5
        r = diagnose(st)
        @test (r.step, r.time) == (step, step * dt)
        @test r.last_source_work ≈ work rtol = 1e-4 atol = 1e-5
        @test r.last_kinetic_change == r.kinetic_energy - before.kinetic_energy
        squares(F) = sum(a -> sum(abs2, a), F)
        stored = DX / 2 * (squares(E) + C^2 * (squares(B) + N * AXIAL^2))
        @test r.field_energy ≈ stored rtol = 1e-5
        for residual in (
            :projected_gauss_error,
            :last_charge_continuity_error,
            :last_longitudinal_ampere_error,
            :last_modified_field_work_residual,
        )
            @testset "$residual" begin
                @test abs(getproperty(r, residual)) <= 2e-5
            end
        end
    end
end

const DAMAGES = [
    "record inventory differs" => saved -> Base.structdiff(saved, (; phase = 0)),
    "family, schema or phase" => saved -> (; saved..., schema = 2),
    "configuration differs" => saved -> (; saved..., configuration = (; n = (N,))),
    "clock differs" => saved -> (; saved..., time = 2saved.time),
    "population inventory differs" => saved -> (; saved..., species = []),
    "native" => saved -> (; saved..., last_impulse = map(a -> a .* NaN32, saved.last_impulse)),
]
opposite(fields) = (; fields..., E = map(-, fields.E))
const DAMAGED_FIELDS =
    ["restored synchronized phase" => saved -> (; saved..., fields = opposite(saved.fields))]
# A single particle makes the sums independent of the order.
@testset "Restart, $shape, $subcycles parts" for (shape, subcycles, refused) in (
    (CIC(), 1, DAMAGES),
    (TSC(), 1, []),
    (PCS(), 1, DAMAGED_FIELDS),
    (CIC(), 2, []),
    (TSC(), 2, []),
    (PCS(), 2, DAMAGED_FIELDS),
)
    fresh() = model_of([ions((0.3, (1, 0, 1)); q = -1)]; shape, subcycles, Bx = AXIAL, SEEDS...)
    check_restart(fresh, step!; refused)
end

@testset "Refused input and steps" begin
    single = [ions((0.3, (1, 0, 0)))]
    build(species = single; options...) = () -> model_of(species; options...)
    closed = grid(Float32, (N,), (DX,), (:pec,))
    check_inputs(
        "requires a periodic Yee grid" =>
            () -> metal_yee_em_stepper(closed, map(resident, single); dt = DT),
        "private Float32 Metal populations" => () -> metal_yee_em_stepper(GRID, single; dt = DT),
        "strictly below the Yee CFL bound" => build(dt = 1 / 2),
        "supports CIC(), TSC() or PCS()" => build(shape = NGP()),
        "fixed charge must be zero or normal" => build(background_charge = 1e-40),
        "Boris coefficient exceeds" => build([ions(; q = 1e38, m = 1e-3)]),
        "initial synchronized phase exceeds" => build([ions((3.5, (0, 0, 0)))]),
        "requires two ordinary CPU or private" => build(E = SEEDS.E[1:1]),
    )
    st = model_of([ions((0.1, (4.1, 0, 0)); q = 0)])
    check_rejected(() -> step!(st), "complete candidate exceeds", st)
    check_rejected(() -> step!(st; dt = DT / 2), "requires its fixed timestep", st)
    # A new start keeps the transverse fields.
    st = model_of(single; SEEDS...)
    step!(st)
    transverse = map(Array, st.fields.E[2:3])
    init!(st)
    s = metal_yee_em_host_snapshot(st)
    @test (s.time, s.step) == (0, 0)
    @test s.fields.E[2:3] == transverse
end
