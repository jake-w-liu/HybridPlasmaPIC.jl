# A uniform electric field that changes in time and moves a charge around a torus.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# The field is linear between these times and zero outside.
const TIMES, FIELDS = [1 / 4, 3 / 4, 3 / 2], [[1.0, -0.5], [2.0, 1.0], [-1.0, 0.5]]
function drive(t)
    i = clamp(searchsortedlast(TIMES, t), 1, 2)
    return FIELDS[i] + (t - TIMES[i]) / (TIMES[i+1] - TIMES[i]) * (FIELDS[i+1] - FIELDS[i])
end
# Simpson's rule between the knots is exact for the field and for its first moment.
function integral(f, a, b)
    total = zeros(2)
    for i = 1:2
        l, u = max(a, TIMES[i]), min(b, TIMES[i+1])
        l < u && (total += (u - l) / 6 * (f(l) + 4f((l + u) / 2) + f(u)))
    end
    return total
end

# On 2×2 unit cells with a neutral background, a charge at (a, b) has the potential
# Q (u(a) u(x) / 16 + u(b) u(y) / 16 + 3 u(a) u(b) u(x) u(y) / 32) with the triangular wave u.
# On the nodes, u is ±1, with the stiffness 4 and the mass 1/3 of a cell along its axis.
wave(x) = 2abs(mod(x, 2) - 1) - 1
slope(x) = 2sign(mod(x, 2) - 1)
function pull(Q, (a, b), (x, y))
    u, v = wave(a), wave(b)
    return -Q * [slope(x) * u * (2 + 3v * wave(y)) / 32, slope(y) * v * (2 + 3u * wave(x)) / 32]
end
stored(Q, (x, y)) = Q^2 * (2wave(x)^2 + 2wave(y)^2 + 3wave(x)^2 * wave(y)^2) / 64

const TORUS, PROFILE = (:periodic, :periodic), (; times = TIMES, fields = Tuple.(FIELDS))
box(walls, split = ()) = CartesianAMRHierarchy(
    (2, 2),
    (2.0, 2.0),
    split;
    periodic = walls .== :periodic,
    neumann = walls .== :insulated,
)
function model(harmonic_field = PROFILE; walls = TORUS, options...)
    ion, clouds = ParticleSet{2,Float64}(1; q = 2, m = 4), YeeTriangularCloud.((1 / 16, 1 / 8))
    foreach((a, x) -> a[1] = x, (ion.x..., ion.v[1:2]..., ion.weight), (1.5, 0.5, 0.5, -0.25, 0.5))
    periodic_neutrality = :grounded in walls ? :require : :neutralize
    options = (; clouds, rtol = 1e-13, periodic_neutrality, harmonic_field, options...)
    return init!(AdaptiveCompositeElectrostaticPIC(box(walls), [ion]; options...), [ion]), [ion]
end
near(a, b) = all(<(1e-11), abs.(a .- b))

@testset "The charge takes the exact impulse and work of the field" begin
    st, species = model()
    X, V, Q, rate, h, total = [1.5, 0.5], [0.5, -0.25], 1, 1 / 2, 1 / 2, 0.0
    for n = 0:3
        t = n * h
        # The field at time s acts on the displacement for the rest of the step. The first kick
        # takes the share 1 - (s - t) / h of the impulse, and the second kick takes the rest.
        early = integral(s -> (1 - (s - t) / h) * drive(s), t, t + h)
        late = integral(s -> (s - t) / h * drive(s), t, t + h)
        half = V + rate * (h / 2 * pull(Q, X, X) + early)
        X += h * half
        V = half + rate * (h / 2 * pull(Q, X, X) + late)
        work = Q * sum((early + late) .* half)
        total += work
        step!(st, species, h)

        result, now = composite_electrostatic_diagnostics(st, species), t + h
        field = TIMES[1] <= now <= TIMES[3] ? drive(now) : zeros(2)
        @test near(first.(species[1].x), mod.(X, 2)) && near(first.(species[1].v), [V; 0])
        point = (0.25, 1.5)
        @test near(composite_electric_field(st, point), [pull(Q, X, point) + field; 0])
        @test near(result.field_energy, stored(Q, X)) && result.accounting_defect == 0
        harmonic = result.harmonic
        @test near(harmonic.field, field) && harmonic.source_time == now
        @test near(harmonic.field_energy, 2 * sum(abs2, field))
        @test near(harmonic.last_work, work) && near(harmonic.cumulative_work, total)
    end
    # The work of the last step remains known when the mesh changes, also after a restart.
    st, species = model()
    step!(st, species, h)
    before = composite_electrostatic_diagnostics(st, species).harmonic
    regrid!(st, species, box(TORUS, ((0, (1, 1)),)))
    twin, others = model()
    H._restore_checkpoint_state!(twin, others, H._checkpoint_state(st, species))
    result = composite_electrostatic_diagnostics(twin, others)
    @test result.harmonic == before && result.accounting_defect == 0
end

# Put another value at one place of a saved state. Names and vector indices lead to it.
function put(new, path...)
    isempty(path) && return old -> new isa Function ? new(old) : new
    key, inner = path[1], put(new, path[2:end]...)
    return function (x)
        if x isa Vector
            y = copy(x)
            y[key] = inner(x[key])
            return y
        end
        names, fields = fieldnames(typeof(x)), []
        for name in names
            push!(fields, name == key ? inner(getfield(x, name)) : getfield(x, name))
        end
        return x isa NamedTuple ? NamedTuple{names}(Tuple(fields)) : typeof(x)(fields...)
    end
end

@testset "A restart is exact, and a damaged file is refused" begin
    transport(new, path...) = put(new, :current, :transport, path...)
    # The energy would still balance if both of these values were wrong.
    shift(s) = merge(
        s,
        (; harmonic_work = s.harmonic_work + 1 // 8, initial_energy = s.initial_energy - 1 // 8),
    )
    check_restart(
        model,
        (st, species) -> step!(st, species, 1 / 2);
        refused = [
            "harmonic work ledger differs" => put(big(1) // big(0), :harmonic_work),
            "harmonic work differs from its represented path" => shift,
            "transport population layout differs" => transport(empty, :old_positions),
            "transport component counts differ" => transport(x -> (x[1], [x[2]; 0]), :winding, 1),
            "transport operands/defect are invalid" =>
                transport(x -> (x[1], [2.0]), :old_positions, 1),
            "lift/rounding receipt differs" => transport(x -> (x[1] .+ 1, x[2]), :defect, 1),
            "crossing receipt differs" => transport(x -> [x; [(big(0), big(0))]], :tiles_after),
        ],
    )
end

@testset "Invalid fields are refused" begin
    @test model((; times = (0, 1), fields = ((0, 0), (0, 0))))[1].harmonic_field == (0.0, 0.0)
    knots(times, fields = ((1, 0), (0, 1))) = () -> model((; times, fields))
    tiny = big(10.0)^-400
    st, species = model()
    fixed = "requires fixed vacuum homogeneous boundaries"
    check_rejected(() -> set_dielectric_permittivity!(st, species, 2), fixed, st, species)
    check_inputs(
        "requires times and fields" => () -> model((; times = (0, 1))),
        "needs equal lists of at least two knots" => knots((0,), ((1, 0),)),
        "times must be nonnegative" => knots((-1, 1)),
        "times must increase strictly at grid precision" => knots((1, 1 + tiny)),
        "needs one finite component per axis at every knot" => knots((0, 1), ((1, 0), (1,))),
        "requires one finite component per axis" => () -> model((1,)),
        "component must survive conversion" => () -> model((tiny, 0)),
        "requires a box without grounded faces" =>
            () -> model((0, 1); walls = (:grounded, :periodic)),
        "must vanish on Neumann axes" => () -> model((0, 1); walls = (:periodic, :insulated)),
        "requires vacuum relative permittivity" => () -> model(; permittivity = 2),
        "requires homogeneous Neumann faces" => () -> model(
            (1, 0);
            walls = (:periodic, :insulated),
            neumann_flux = ((0, 0), (1, -1)),
        ),
    )
end
