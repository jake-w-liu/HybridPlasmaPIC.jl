# Run with two ranks. Pass the step count, IO count, an output directory
# and optionally the first run's output directory for cross-revision replay.
# Pass only "agreement" to compare the two read-only checks on the same state.
using HybridPlasmaPIC, MPI, PencilArrays, PencilFFTs, Serialization

const H = HybridPlasmaPIC
H.FFTW.set_num_threads(1)
MPI.Init()
const comm = MPI.COMM_WORLD
const rank = MPI.Comm_rank(comm)
@assert MPI.Comm_size(comm) == 2
const grid = distributed_fourier_grid((4, 4, 4), (4.0, 4.0, 4.0); comm, process_grid = (2, 1))

function showroot(x)
    if rank == 0
        println(x)
        flush(stdout)
    end
end

# n = 0 selects electrostatic PIC. Positive n gives the EMPIC substep count.
function make(n; collide = false)
    p = [ParticleSet{3,Float64}(1; q) for q in (-1, 1)]
    for ps in p
        fill!(ps.x[1], 0.5)
        fill!(ps.x[2], 0.5 + rank * 2 + 0.25 * ps.q)
        fill!(ps.x[3], 0.5)
        fill!(ps.id, rank + 1)
    end
    if n == 0
        a = distributed_electrostatic_pic(grid, p; grid_dc = :project)
        collide || init_espic!(a, p)
    else
        a = distributed_empic(grid, p; grid_dc = :project, c = 1, n_sub = n)
        fill!(parent(a.E[2]), 0.25)
        collide || init_empic!(a, p)
    end
    if collide
        wrap = n == 0 ? distributed_collisional_electrostatic_pic : distributed_collisional_empic
        a = wrap(
            a,
            p;
            step_policy = :variable,
            dt = 1 / 8,
            collision_seed = 42,
            coulomb_log = zeros(2, 2),
            epsilon0 = 1.0,
            weight_to_number = 1.0,
        )
        init!(a, p)
    end
    return a
end

# Synchronize before the call. Report the slower rank's time and the sum
# of the two ranks' allocated bytes, excluding the measurement reductions.
function sample(f)
    MPI.Barrier(comm)
    r = @timed f()
    return MPI.Allreduce(r.time, max, comm), MPI.Allreduce(r.bytes, +, comm)
end

function describe(v)
    median(x) = sort(x)[cld(length(x), 2)]
    return (microseconds = round(1e6 * median(first.(v)); digits = 1), bytes = median(last.(v)))
end

function performance(n, collide)
    a = make(n; collide)
    other = make(n; collide)
    function advance(s)
        if collide
            step!(s, s.species, 1 / 16)
        elseif n == 0
            step_espic!(s, s.owners, 1 / 16)
        else
            step_empic!(s, s.owners, 1 / 16)
        end
    end
    function diagnose(s)
        p = collide ? s.species : s.owners
        return n == 0 ? electrostatic_diagnostics(s, p) : electromagnetic_diagnostics(s, p)
    end
    function signature(s)
        m = collide ? s.inner : s
        fields = n == 0 ? (m.E..., m.rho) : (m.E..., m.B..., m.J..., m.rho_n, m.rho_np1)
        return deepcopy((
            diagnose(s),
            map(parent, fields),
            [(p.x, p.v, p.id, p.weight, p.tag) for p in m.owners],
        ))
    end
    token = "case-$(n)-$(collide)"
    directory = joinpath(ARGS[1], token)
    f1() = advance(a)
    f2() = diagnose(a)
    f3() = save_mpi_checkpoint(directory, a)
    f4() = load_mpi_checkpoint!(other, directory)
    # Warm every operation once, including one positive step.
    for f in (f1, f2, f3, f4)
        sample(f)
    end
    steps = [sample(f1) for _ = 1:steps_per_case]
    diagnostics = [sample(f2) for _ = 1:steps_per_case]
    save = [sample(f3) for _ = 1:files_per_case]
    load = [sample(f4) for _ = 1:files_per_case]
    # Compare the current and next endpoints, including particles and fields.
    snapshot = signature(a)
    @assert isequal(signature(other), snapshot)
    advance(a)
    advance(other)
    next = signature(a)
    @assert isequal(next, signature(other))
    if length(ARGS) > 1
        disk = deserialize(joinpath(ARGS[2], token * "-rank-$(rank)"))
        @assert isequal(disk, (snapshot, next))
        load_mpi_checkpoint!(other, joinpath(ARGS[2], token))
        @assert isequal(signature(other), snapshot)
        advance(other)
        @assert isequal(signature(other), next)
    end
    serialize(joinpath(ARGS[1], token * "-rank-$(rank)"), (snapshot, next))
    peak = MPI.Allreduce(Sys.maxrss(), max, comm)
    showroot((;
        n,
        collide,
        steps = describe(steps),
        diagnostic = describe(diagnostics),
        save = describe(save),
        load = describe(load),
        peak,
        replay = length(ARGS) > 1,
    ))
end

# Compare the extra check on valid clocks. Every actual step uses the public
# standalone solver with the check enabled. Alternate which probe goes first.
function agreement()
    ext = Base.get_extension(H, :HybridPlasmaPICPencilFFTSExt)
    st = make(1)
    context = "Distributed electromagnetic step"
    probe(standalone) = ext._pencil_empic_agreement(st, st.owners, context; standalone)
    checked() = probe(true)
    shared() = probe(false)
    step_empic!(st, st.owners, 1 / 16)
    @assert isequal(checked(), shared())
    sample(checked)
    sample(shared)
    added, common = Tuple{Float64,Int}[], Tuple{Float64,Int}[]
    for i = 1:101
        step_empic!(st, st.owners, 1 / 16)
        for j = 1:9
            if isodd(i + j)
                push!(added, sample(checked))
                push!(common, sample(shared))
            else
                push!(common, sample(shared))
                push!(added, sample(checked))
            end
        end
    end
    delta = map((a, b) -> (a[1] - b[1], a[2] - b[2]), added, common)
    showroot((;
        pairs = length(added),
        checked = describe(added),
        shared = describe(common),
        difference = describe(delta),
    ))
end

showroot((;
    julia = VERSION,
    mpi = pkgversion(MPI),
    ranks = MPI.Comm_size(comm),
    workdir = pathof(H),
))
if ARGS == ["agreement"]
    agreement()
else
    const steps_per_case = parse(Int, popfirst!(ARGS))
    const files_per_case = parse(Int, popfirst!(ARGS))
    @assert all(x -> x > 0 && isodd(x), (steps_per_case, files_per_case))
    @assert length(ARGS) in (1, 2)
    for collide in (false, true), n in (0, 1, 2)
        performance(n, collide)
    end
end
MPI.Barrier(comm)
