# Two-rank occupancy sweep for the distributed hybrid wave.
#   mpiexec -n 2 julia -t1 --project=ENV benchmark/pencil_hybrid_collision_cost.jl [results]
# Use the same script against each source checkout. An optional
# output directory gets one profile per rank of the fourth dense step.
# Use "write DIRECTORY" then "replay DIRECTORY" in fresh launches to check
# rejection and continuation of the first fine unequal-step wave.
using PencilFFTs, Profile, SHA, Serialization
include("pencil_hybrid_collision_order.jl")

# Compare the arrays, step and source phase (including the exact work).
# Only a hash crosses ranks. Serialization needs the same Julia environment.
function wave_fingerprint(model)
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
    fields = map(parent, ext._pencil_hybrid_field_arrays(model.inner.fields))
    clock = ext._pencil_hybrid_saved_clock(model.inner, model)
    particles = [(ps.x, ps.v, ps.weight, ps.id, ps.tag, ps.q, ps.m) for ps in model.species]
    io = IOBuffer()
    serialize(io, (fields, clock, particles))
    return bytes2hex(sha256(take!(io)))
end

function wave_restart(grid, mode, directory)
    comm = grid.fft.comm
    run = _SPLIT_RUNS.unequal
    intervals = last(run.steps) .* run.pattern
    build() = wave_model(grid, PER_SLICE, run, intervals, 593, :coulomb_boris_coulomb)
    advance!(model, i) = step!(model, model.species, intervals[mod1(i, 2)]; NB = 4)
    model = build()
    middle, endpoint = joinpath(directory, "middle"), joinpath(directory, "endpoint")
    if mode == "write"
        init!(model, model.species)
        foreach(i -> advance!(model, i), 1:15)
        save_mpi_checkpoint(middle, model)
    else
        load_mpi_checkpoint!(model, middle)
        # A duplicate in the opening collision on just one rank must leave
        # every rank at the accepted boundary, ready to retry the short step.
        ids = first(model.species).id
        original = copy(ids)
        MPI.Comm_rank(comm) == 0 && fill!(ids, first(ids))
        before = wave_fingerprint(model)
        refused = try
            advance!(model, 16)
            false
        catch err
            message = sprint(showerror, err)
            occursin(MPI.Comm_rank(comm) == 0 ? "distinct particle IDs" : "another", message)
        end
        intact = refused && !model.busy[] && wave_fingerprint(model) == before
        MPI.Allreduce(Int(intact), min, comm) == 1 || error("failed opening changed state")
        copyto!(ids, original)
    end
    model.source_count == 15 && model.inner.last_dt[] == first(intervals) ||
        error("restart lost unequal-step phase")
    middle_digest = MPI.gather(wave_fingerprint(model), comm)
    foreach(i -> advance!(model, i), 16:32)
    if mode == "write"
        save_mpi_checkpoint(endpoint, model)
    else
        uninterrupted = load_mpi_checkpoint!(build(), endpoint)
        same = wave_fingerprint(model) == wave_fingerprint(uninterrupted)
        MPI.Allreduce(Int(same), min, comm) == 1 || error("retry differs from uninterrupted run")
    end
    digest = MPI.gather(wave_fingerprint(model), comm)
    a = wave_amplitude(model)
    show_row(comm; mode, middle_digest, digest, a, model.source_count, model.source_time)
end

function measure_wave(grid, n, profiledir)
    comm = grid.fft.comm
    advance!(model) = step!(model, model.species, 0.25; NB = 4)
    function start()
        model = wave_model(grid, n, _SPLIT_RUNS.two_sided, (1.0,), 601, :coulomb_boris_coulomb)
        return init!(model, model.species)
    end
    MPI.Barrier(comm)
    cost = @timed start()
    model = cost.value
    setup, setupgc, setupbytes = slowest_sample(cost, comm)
    show_row(comm; n, setup, setupgc, setupbytes)
    for s = 1:3
        MPI.Barrier(comm)
        sample = @timed advance!(model)
        time, gc, bytes = slowest_sample(sample, comm)
        digest = MPI.gather(wave_fingerprint(model), comm)
        peak = MPI.Allreduce(Int(Sys.maxrss()), max, comm)
        a = wave_amplitude(model)
        show_row(comm; n, s, a, time, gc, bytes, peak, digest)
    end
    if n == 65536 && profiledir !== nothing
        Profile.clear()
        MPI.Barrier(comm)
        @profile advance!(model)
        path = joinpath(mkpath(profiledir), "profile-rank$(MPI.Comm_rank(comm)).txt")
        open(path, "w") do io
            Profile.print(io; format = :flat, sortedby = :count, mincount = 30)
            Profile.print(io; format = :tree, mincount = 100)
        end
    end
end

function wave_cost(args)
    comm = MPI.COMM_WORLD
    MPI.Comm_size(comm) == 2 || error("launch two MPI ranks for this comparison")
    if length(args) == 2 && first(args) in ("write", "replay")
        grid = distributed_fourier_grid(CELLS, LENGTHS; comm, process_grid = (2, 1))
        return wave_restart(grid, args...)
    end
    length(args) <= 1 || error("expected an optional profile directory")
    grid = distributed_fourier_grid((4, 2, 2), (2π, 2.0, 2.0); comm, process_grid = (2, 1))
    show_row(
        comm;
        version = VERSION,
        ranks = MPI.Comm_size(comm),
        threads = Threads.nthreads(),
        cpu = Sys.CPU_NAME,
        mpi = pkgversion(MPI),
        pencils = pkgversion(PencilArrays),
        fft = pkgversion(PencilFFTs),
        fftw = pkgversion(FFTW),
        spectral = pkgversion(HybridPlasmaPIC.SpectralOperators),
    )
    for n in (128, 2048, 8192, 65536)
        measure_wave(grid, n, isempty(args) ? nothing : first(args))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    MPI.Init()
    wave_cost(ARGS)
end
