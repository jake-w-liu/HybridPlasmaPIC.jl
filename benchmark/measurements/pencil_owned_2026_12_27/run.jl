# Run on two ranks with arguments OUTPUT LABEL. The two source revisions
# write distinct labels to the same shared scratch directory.
using HybridPlasmaPIC, MPI, PencilArrays, PencilFFTs, SHA
ensure_mpi_initialized!()
const COMM = MPI.COMM_WORLD
const RANK = Int(MPI.Comm_rank(COMM))
const RANKS = Int(MPI.Comm_size(COMM))
const HPIC = HybridPlasmaPIC
const EXT = Base.get_extension(HPIC, :HybridPlasmaPICPencilFFTSExt)
RANKS == 2 || error("The drift fixture uses two y pencils")
const D = abspath(ARGS[1])
const label = ARGS[2]
const short = length(ARGS) > 2 && ARGS[3] == "short"
RANK == 0 && mkpath(D)
MPI.Barrier(COMM)
MPI.Allreduce(Int(isfile(joinpath(D, "$label.$RANK.txt"))), max, COMM) == 0 ||
    error("Use a fresh output directory or label")
const N = (8, 24, 8)
const L = Float64.(N)
const samples = short ? 5 : 21
const dt = 1.0
const wave = Ref(false)
const G = distributed_fourier_grid(N, L; process_grid = (RANKS, 1))
const layout = EXT._pencil_particle_layout(G)
const BOX = layout.by_rank[RANK+1]

function logit(msg)
    open(joinpath(D, "$label.$RANK.txt"), "a") do io
        println(io, msg)
    end
end

# A unit stationary background and 24 extra ions per pencil. Two more
# ions leave rank zero so the receiving predictor has to grow.
function ions(; scatter = true)
    cells = CartesianIndices(BOX)
    extra = scatter ? N[2] + (RANK == 0 ? 2 : 0) : 0
    ps = ParticleSet{3,Float64}(length(cells) + extra; q = 1.0, m = 1.0)
    foreach(a -> fill!(a, 0.0), ps.v)
    fill!(ps.weight, 1.0)
    for (i, I) in enumerate(cells)
        for k = 1:3
            ps.x[k][i] = I[k] - 0.5
        end
    end
    for p = 1:extra
        i = p + length(cells)
        ps.x[1][i] = 1.5
        ps.x[2][i] = first(BOX[2]) - 0.5
        ps.x[3][i] = 1.5
        ps.weight[i] = 0.125
        ps.v[2][i] = 2.0 * ((p <= N[2] ? p : N[2] ÷ 4 + 1) - first(BOX[2]))
    end
    assign_global_particle_ids!(ps, RANK * 100_000 + 1)
    return [ps]
end

function model(shape; scatter = true)
    species = ions(; scatter)
    m = distributed_hybrid(G, species, HybridModel(IsothermalElectrons(0.0); nfloor = 1 / 4); shape)
    foreach(a -> fill!(parent(a), 0.0), m.fields.B)
    if wave[]
        bx = PencilArrays.global_view(m.fields.B[1])
        for I in CartesianIndices(BOX)
            bx[I] = sinpi((I[2] - 1) / 12) / 1024
        end
    end
    init!(m, species)
    m
end

function digest(m)
    io = IOBuffer()
    for ps in m.owners, a in (ps.x..., ps.v..., ps.id, ps.weight, ps.tag)
        write(io, a)
    end
    for a in EXT._pencil_hybrid_field_arrays(m.fields)
        write(io, parent(a))
    end
    return bytes2hex(sha256(take!(io)))
end

function measure(f)
    f()
    short || f()
    GC.gc()
    map(1:5) do _
        MPI.Barrier(COMM)
        t = @timed f()
        return (t.time * 1000, t.bytes)
    end
end

# Restore the same field and marked population before each timed step.
function measure_step(m, original, seed)
    advance() = step!(m, m.owners, dt)
    advance()
    GC.gc()
    times = map(1:samples) do _
        foreach(copyto!, map(parent, m.fields.B), seed)
        init!(m, deepcopy(original))
        MPI.Barrier(COMM)
        t = @timed advance()
        return (t.time * 1000, t.bytes)
    end
    return times
end

function observe_shape(shape; scatter = true)
    logit((shape = shape, scatter = scatter, wave = wave[]))
    m = model(shape; scatter)
    original = deepcopy(m.owners)
    seed = map(a -> copy(parent(a)), m.fields.B)
    setup = measure(() -> init!(m, deepcopy(original)))
    steps = measure_step(m, original, seed)
    initial_digest = digest(m)
    diagnostics = measure(() -> hybrid_diagnostics(m, m.owners))
    root = joinpath(D, "$label-$shape-$scatter")
    save = measure(() -> save_mpi_checkpoint(root, m))
    target = model(shape; scatter = false)
    load = measure(() -> load_mpi_checkpoint!(target, root))
    @assert digest(target) == initial_digest
    step!(target, target.owners, dt / 2)
    step!(m, m.owners, dt / 2)
    @assert digest(m) == digest(target)
    logit((
        orig = length(only(original).id),
        post = length(only(m.owners).id),
        initial_digest = initial_digest,
        continuation = digest(m),
        setup = setup,
        steps = steps,
        diagnostics = diagnostics,
        save = save,
        load = load,
        peak = Sys.maxrss(),
    ))
    RANK == 0 && println("done ", shape, " ", scatter)
end

# Count the actual requests in a separate pass after every timing sample.
# Only the temporary process gets a new method. Fail if the observation
# site changes.
function instrumentation()
    code = read(joinpath(pkgdir(HPIC), "ext/pencil_particles.jl"), String)
    code = replace(code, "\r\n" => "\n")
    gather = code[first(findfirst("function _pencil_gather_fields(", code)):first(
        findfirst("function _pencil_at_midpoints(", code),
    )-1]
    count("(reach, nodes),", gather) == 1 || error("The request construction changed")
    gather = replace(
        gather,
        "(reach, nodes)," => """push!(Main.obs, (; reach=reach.size, requests=sum(length,nodes),count=sum(ps->length(ps.weight),species)))
(reach, nodes),""",
    )
    Base.include_string(EXT, gather, "local-observer.jl")
end

const obs = Any[]
logit((
    VERSION,
    Base.pkgversion(MPI),
    Base.pkgversion(PencilArrays),
    Base.pkgversion(PencilFFTs),
    Base.pkgversion(HPIC.SpectralOperators),
    pathof(HPIC),
    Threads.nthreads(),
    RANKS,
    BOX,
))
observe_shape(CIC(); scatter = false)
for shape in (CIC(), TSC(), PCS())
    observe_shape(shape)
end
# Like the original runs, the final magnetic CIC checkpoint supersedes
# the scatter-only CIC checkpoint. Both have complete timing records.
wave[] = true
observe_shape(CIC())
wave[] = false
instrumentation()

function witness(shape)
    m = model(shape)
    empty!(obs)
    step!(m, m.owners, dt)
    logit((
        shape = shape,
        obs = obs,
        ids = length(only(m.owners).id),
        digest = digest(m),
        fields = prod(N),
        owned = prod(length, BOX),
    ))
    @assert length(obs) == 2
    @assert first(obs).requests == (shape isa CIC ? 64 : 192)
    @assert minimum(parent(m.fields.n)) >= 1.0
end
for shape in (CIC(), TSC(), PCS())
    witness(shape)
end
MPI.Barrier(COMM)
