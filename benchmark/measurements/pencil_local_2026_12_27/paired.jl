# Interleave revisions on both MPI ranks. Use only for the bare isothermal
# fixture. The collisional wrapper has separate methods outside this run.
const ROOT = normpath(joinpath(@__DIR__, "..", "..", ".."))
const ORIGINAL = "9587b74bedb975d264fc5c6884d7b92f3ed6ab88"
const BEFORE = "0b9ef31349da50aad8bec532bfe5f0c47460e1cd"
function excerpt(code, start, stop)
    a = first(findfirst(start, code))
    b = first(findnext(stop, code, a))
    return code[a:b-1]
end
function source(revision, file)
    ref = string(revision, ":ext/", file)
    return read(`git -C $ROOT show $ref`, String)
end

# Load the existing particle generator and field signature with no timings
# or method changes from the original experiment.
fixture = read(joinpath(@__DIR__, "..", "pencil_owned_2026_12_27", "run.jl"), String)
if length(ARGS) == 3 && ARGS[3] == "large"
    fixture = replace(fixture, "const N = (8, 24, 8)" => "const N = (16, 32, 16)")
end
Base.include_string(Main, excerpt(fixture, "using HybridPlasmaPIC", "function measure(f)"))
isdefined(EXT, :_pencil_stencil_window) || error("Start from the local-window revision")

# Keep the same package, model constructors, FFT plans and MPI library.
# Install only the methods that differ in the exercised bare hybrid path.
function install(revision)
    pic = source(revision, "pencil_particles.jl")
    code = excerpt(pic, "function _pencil_stencil_block(", "function _pencil_at_midpoints(")
    code *=
        excerpt(pic, "function _pencil_certified_moments!(", "function _pencil_deposit_moments!(")
    if revision == ORIGINAL
        hy = source(revision, "pencil_hybrid.jl")
        code *= excerpt(
            hy,
            "function _pencil_hybrid_predictor!(",
            "function _pencil_hybrid_copy_fields!(",
        )
        code *= excerpt(
            hy,
            "_pencil_hybrid_opening_particles!(::Nothing",
            "function _pencil_hybrid_integer_fields!(",
        )
    end
    Base.include_string(EXT, code, "methods-$revision.jl")
    return Base.get_world_counter()
end

function restore!(m, initial)
    foreach(a -> fill!(parent(a), 0.0), m.fields.B)
    init!(m, deepcopy(initial))
    return nothing
end
advance!(m) = step!(m, m.owners, 1.0)
world_now() = Base.tls_world_age()
function compare(worlds, shape, scatter)
    models = map(worlds) do world
        @assert Base.invoke_in_world(world, world_now) == world
        Base.invoke_in_world(world, model, shape; scatter)
    end
    initial = deepcopy(models[1].owners)
    function trial(i)
        world, m = worlds[i], models[i]
        Base.invoke_in_world(world, restore!, m, initial)
        MPI.Barrier(COMM)
        t = @timed Base.invoke_in_world(world, advance!, m)
        return (t.time * 1000, t.bytes)
    end
    for _ = 1:3, i = 1:3
        trial(i)
    end
    signatures = map(digest, models)
    @assert allequal(signatures)
    GC.gc()
    orders = ((1, 2, 3), (3, 2, 1), (2, 3, 1), (1, 3, 2), (3, 1, 2), (2, 1, 3))
    samples = ntuple(_ -> Tuple{Float64,Int}[], 3)
    for _ = 1:10, order in orders
        for i in order
            push!(samples[i], trial(i))
        end
        @assert map(digest, models) == signatures
    end
    logit((
        shape = shape,
        scatter = scatter,
        digest = first(signatures),
        initial = samples[1],
        before = samples[2],
        after = samples[3],
    ))
    RANK == 0 && println("paired ", shape, " ", scatter)
end

const AFTER_WORLD = Base.get_world_counter()
const BEFORE_WORLD = install(BEFORE)
const ORIGINAL_WORLD = install(ORIGINAL)
const WORLDS = (ORIGINAL_WORLD, BEFORE_WORLD, AFTER_WORLD)
logit((VERSION, Threads.nthreads(), pathof(HPIC), N, RANK, WORLDS))
compare(WORLDS, CIC(), false)
compare(WORLDS, CIC(), true)
compare(WORLDS, PCS(), true)
MPI.Barrier(COMM)
