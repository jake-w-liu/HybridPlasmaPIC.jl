# Time of Boris kicks and whole hybrid steps on two revisions.
# Each observation is a fresh single-threaded process, and the revisions alternate. Both
# checkouts need the same instantiated Project.toml and Manifest.toml, which
# shared_environment.jl copies to the baseline.
#
#   julia --threads=1 --project=. benchmark/particle_kicks.jl BASELINE
#
# The baseline of the recorded results is 14309937, before the check of each particle.
# Times are observations without a gate. Both revisions must reach the same bits.
using Serialization

const CURRENT = realpath(joinpath(@__DIR__, ".."))
# A thermal population contains slow particles, and one at rest takes its whole
# speed from the electric field. Both defeat a bound for the whole population.
const CASES = [(load, T) for load in ("thermal", "resting") for T in ("Float64", "Float32")]
const ROUNDS = 3
const REPEATS = 7

# The parent stays free of the package. Only children load it.
if !isempty(ARGS) && ARGS[1] == "--child"
    using HybridPlasmaPIC
    using Random: Xoshiro
end

function population(load, ::Type{T}, n, per_cell) where {T}
    g = FourierGrid(n, ntuple(_ -> T(2π), 3))
    ps = ParticleSet{3,T}(prod(n) * per_cell; q = one(T), m = one(T))
    rng = Xoshiro(1)
    load_uniform!(ps, rng, ntuple(_ -> zero(T), 3), g.L)
    vth = load == "thermal" ? T(0.3) : zero(T)
    load_maxwellian!(ps, rng, ntuple(_ -> zero(T), 3), ntuple(_ -> vth, 3))
    set_density_weight!(ps, one(T), g)
    return g, ps, rng
end

function child(load, ::Type{T}, path) where {T}
    dt = T(0.05)
    g, ps, rng = population(load, T, (16, 16, 16), 32)
    count = nparticles(ps)
    E = ntuple(_ -> T(0.1) .* randn(rng, T, count), 3)
    B = ntuple(c -> T(c == 1) .+ T(0.1) .* randn(rng, T, count), 3)
    start = deepcopy(ps.v)
    kick() = (foreach(copyto!, ps.v, start); @elapsed push_gathered!(ps, E, B, dt))
    kick()
    kick_time = minimum(_ -> kick(), 1:REPEATS)
    kicked = deepcopy((ps.x, ps.v))
    es = EMPIC(FourierGrid((4,), (T(4),)), count; relativistic = true, c = T(10))
    line = ParticleSet{1,T}(count; q = one(T), m = one(T))
    function relativistic_kick()
        foreach(copyto!, line.v, start)
        return @elapsed HybridPlasmaPIC._push_velocities!(es, line, E, B, dt)
    end
    relativistic_kick()
    relativistic_time = minimum(_ -> relativistic_kick(), 1:REPEATS)

    g, ps, _ = population(load, T, (16, 16, 16), 32)
    st = HybridStepper(g, HybridModel(IsothermalElectrons(T(0.1))), CIC(), count)
    fill!(st.fields.B[1], one(T))
    for I in CartesianIndices(g.n)
        st.fields.B[2][I] = T(0.1) * sinpi(T(2) * T(I[1] - 1) / T(g.n[1]))
    end
    init!(st, ps)
    advance() = @elapsed step!(st, ps, dt; NB = 2)
    advance()
    step_time = minimum(_ -> advance(), 1:REPEATS)
    serialize(path, (kicked, line.v, (ps.x, ps.v), st.fields.B, st.fields.E))
    times = (kick_time, relativistic_time, step_time)
    println("KICKS ", join(1e9 .* times ./ count, ' '))
    return nothing
end

function observe(root, (load, T))
    return mktempdir() do directory
        path = joinpath(directory, "state.bin")
        command = `$(Base.julia_cmd()) --startup-file=no --threads=1 --project=$root`
        output = read(`$command $(@__FILE__) --child $load $T $path`, String)
        fields = split(only(filter(startswith("KICKS "), split(output, '\n'))))
        kick_ns, relativistic_ns, step_ns = parse.(Float64, fields[2:4])
        return (; kick_ns, relativistic_ns, step_ns, state = deserialize(path))
    end
end

middle(values) = sort(values)[(end+1)÷2]

function compare(case, baseline)
    before, after = NamedTuple[], NamedTuple[]
    for round = 1:ROUNDS
        order = ((baseline, before), (CURRENT, after))
        for (root, rows) in (isodd(round) ? order : reverse(order))
            push!(rows, observe(root, case))
        end
    end
    for (revision, rows) in (("baseline", before), ("current", after))
        kick_ns = middle([row.kick_ns for row in rows])
        relativistic_ns = middle([row.relativistic_ns for row in rows])
        step_ns = middle([row.step_ns for row in rows])
        println((; load = case[1], type = case[2], revision, kick_ns, relativistic_ns, step_ns))
    end
    flush(stdout)
    isequal(first(before).state, first(after).state) ||
        error("The revisions reach different states for $case")
    return nothing
end

if !isempty(ARGS) && ARGS[1] == "--child"
    length(ARGS) == 4 || error("Usage: particle_kicks.jl --child LOAD TYPE STATE")
    child(ARGS[2], Dict("Float64" => Float64, "Float32" => Float32)[ARGS[3]], ARGS[4])
else
    length(ARGS) == 1 || error("Usage: particle_kicks.jl BASELINE")
    println("Times are nanoseconds per particle")
    foreach(case -> compare(case, realpath(ARGS[1])), CASES)
end
