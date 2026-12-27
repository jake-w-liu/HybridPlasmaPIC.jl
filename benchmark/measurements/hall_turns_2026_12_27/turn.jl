using HybridPlasmaPIC, Test, Random, Statistics
const H = HybridPlasmaPIC
const Q = H._exact_rational
const BASELINE = only(ARGS) == "baseline"
@assert BASELINE || only(ARGS) == "fixed"
println((; julia = VERSION, cpu = Sys.CPU_NAME))
function run(T, sign, weight)
    q = T(2sign)
    potential = T(3sign)
    walls = H._open_hall_ion_boundary((1, 1), T, 2; sheath_potential = (potential, zero(T)))
    p = ParticleSet{2,T}(0; q, m = 1)
    history = H._open_hall_empty_ion_wall(walls, 2)
    exits = [H._OpenHallExchange() for _ = 1:2]
    x, v = T.((1 / 4, 0)), T.((-2, 0, 0))
    lengths = T.((2, 3))
    box = (T(1 / 8), Q(1 / 8), lengths, walls)
    moved = H._open_hall_advance_ion!(history, 1, p, x, v, weight, box...)
    @test moved.face == 0 && moved.velocity[1] == 2
    validate(rows) =
        H._open_hall_validate_ion_wall(walls, rows, exits, first(lengths), 1, [(q, p.m)])
    @test isnothing(validate(history))
    r = first(history)
    @test r.wall.reflection.normal_impulse == -4Q(weight)
    @test r.blocked_charge == Q(q) * Q(weight)
    @test r.blocked_normal_energy == 2Q(weight)
    accepted = Int[]
    for multiple in (0, 1, 3, 6)
        iszero(weight) && continue
        revision = H._OpenHallSheathWall(
            r.wall,
            r.blocked_contacts,
            r.blocked_charge,
            multiple * Q(weight),
            r.collected_normal_energy,
            r.material_normal_energy,
            r.material_energy,
            r.sheath_work,
        )
        try
            validate([revision, last(history)])
            push!(accepted, multiple)
        catch err
            err isa ArgumentError && occursin("normal energy barrier", sprint(showerror, err)) ||
                rethrow()
        end
    end
    println((; T, q, weight, accepted))
    @test accepted == (BASELINE && !iszero(weight) ? [0, 1, 3, 6] : Int[])
end

function cost(T)
    rng = Xoshiro(432)
    inputs = T.(rand(rng, 32768))
    trial() = sum(x -> flux_per_density(x, T(0.5)), inputs)
    total = trial()
    bytes = @allocated trial()
    times = [@elapsed(trial()) for _ = 1:11]
    println((;
        T,
        count = length(inputs),
        total,
        bytes,
        ns = 1e9 * median(times) / length(inputs),
        times,
    ))
end

@testset "Exact turn and small speeds in $T" for T in (Float32, Float64)
    u = nextfloat(zero(T))
    f = flux_per_density(u, u)
    p = ParticleSet{1,T}(0)
    count =
        inject_face_1d!(p, Xoshiro(31), 0, 1, 1, u, u, (0, 0), 0, 1, u, Ref(0.0), Ref(UInt64(1)))
    println((; T, u, f, count))
    @test f == (BASELINE ? zero(T) : u)
    @test count == (BASELINE ? 0 : 1)
    for sign in (-1, 1), w in (zero(T), u, one(T))
        run(T, sign, w)
    end
    cost(T)
end
