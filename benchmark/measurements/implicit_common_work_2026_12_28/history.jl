using HybridPlasmaPIC,
    Test, MPI, PencilFFTs, PencilArrays, Serialization, SHA, MPIPreferences, LinearAlgebra
ensure_mpi_initialized!()
const comm = MPI.COMM_WORLD
const root = MPI.Comm_rank(comm) == 0
const ranks = Int(MPI.Comm_size(comm))
const layouts = ((ranks, 1), (1, ranks))
const h, h2 = 3 / 8, 1 / 8
const N = (5, 5, 5)
const mode, label = ARGS
const out = joinpath(@__DIR__, "history-$label")
root &&
    @show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads() MPIPreferences.binary MPI.Get_library_version() ranks Base.pkgversion.((
        MPI,
        PencilFFTs,
        PencilArrays,
    ))
file = "benchmark/measurements/implicit_history_2026_12_28/mpi-hist.jl"
source = read(file, String)
include_string(
    Main,
    source[first(findfirst("function build(", source)):first(
        findfirst("function compare!", source),
    )-1],
    file,
)
function measure(f, trial, label)
    MPI.Barrier(comm)
    m = @timed f()
    data = MPI.Allreduce([m.time, m.bytes, Sys.maxrss()], max, comm)
    root && println((
        trial = trial,
        op = label,
        time = data[1],
        bytes = Int(data[2]),
        peak = Int(data[3]),
    ))
    return m.value
end
function compare(a, b, T, exact)
    da, db = digest(a), digest(b)
    @test (da.time, da.step, da.h) == (db.time, db.step, db.h)
    exact && @test isequal(da, db)
    err = maximum(maximum(abs, x .- y) for (x, y) in zip(da.fields, db.fields))
    v = zero(T)
    for (p, q) in zip(da.particles, db.particles)
        @test sort(p[4]) == sort(q[4])
        for (i, id) in pairs(p[4])
            j = only(findall(==(id), q[4]))
            @test p[3][i] == q[3][j] && p[5][i] == q[5][j]
            for (x, y) in zip((p[1]..., p[2]...), (q[1]..., q[2]...))
                v = max(v, abs(x[i] - y[j]))
            end
        end
    end
    errors = MPI.Allreduce([err, v], max, comm)
    root && println((; T, exact, field = errors[1], particle = errors[2]))
    @test maximum(errors) <= (exact ? 0.0 : 128max(1e-10, 128eps(T)))
end
function mutate!(jraw, j, method, T, last)
    multiplier = method == :multiple ? 2 : 1
    foreach((r, c) -> r .= multiplier .* c, jraw, j)
    method == :independent && last && (jraw[1][1] += eps(T))
end
function corrupt!(dir, path, method, T)
    env = deserialize(path)
    man = deserialize(IOBuffer(env.payload))
    sha = collect(man.rank_sha256)
    for i in eachindex(sha)
        name = joinpath(dir, man.generation, man.rank_files[i])
        state = deserialize(name)
        mutate!(state.fields.Jraw, state.fields.J, method, T, i == lastindex(sha))
        serialize(name, state)
        sha[i] = bytes2hex(sha256(read(name)))
    end
    io = IOBuffer()
    serialize(io, merge(man, (; rank_sha256 = Tuple(sha))))
    payload = take!(io)
    serialize(path, merge(env, (; payload, sha256 = bytes2hex(sha256(payload)))))
end
function outcome(f)
    result = try
        f()
        "accepted"
    catch e
        sprint(showerror, e)
    end
    accepted = MPI.Allreduce(Int(result == "accepted"), +, comm)
    @test accepted in (0, ranks)
    return result
end
function damaged!(T, st)
    r = st.last_report
    @test r.raw_work != r.current_work != 0
    root && println((; T, Wraw = Float64(r.raw_work), W = Float64(r.current_work)))
    raw = map(parent, st.fields.Jraw)
    current = map(parent, st.fields.J)
    original = map(copy, raw)
    alt = build(T, last(layouts), false)
    init!(alt, alt.owners)
    initial = digest(st)
    for method in (:equal, :multiple, :independent)
        pathdir = MPI.bcast(root ? mktempdir() : "", 0, comm)
        path = save_mpi_checkpoint(pathdir, st)
        root && corrupt!(pathdir, path, method, T)
        MPI.Barrier(comm)
        restored = outcome(() -> load_mpi_checkpoint!(alt, pathdir; repartition = true))
        mutate!(raw, current, method, T, MPI.Comm_rank(comm) == ranks - 1)
        changed = digest(st)
        diag = outcome(() -> implicit_em_diagnostics(st))
        validated = outcome(() -> step!(st, st.owners, zero(T)))
        save = outcome(() -> save_mpi_checkpoint(joinpath(pathdir, "nested"), st))
        @test isequal(changed, digest(st)) && !st.busy
        foreach(copyto!, raw, original)
        @test isequal(initial, digest(st))
        @test step!(st, st.owners, 0) === st
        root && println((; T, method, diag, validated, save, restored))
        if mode != "write"
            @test alt.step[] == 0 && !alt.busy
            @test all(
                x -> occursin("current differs from the reported grid work", x),
                (diag, validated, save, restored),
            )
        end
    end
    flush(stdout)
end
function run(T)
    destination = joinpath(out, string(T))
    one = joinpath(destination, "one")
    two = joinpath(destination, "two")
    if mode == "write"
        st = build(T, first(layouts), true)
        init!(st, st.owners)
        step!(st, st.owners, h)
        save_mpi_checkpoint(one, st)
        step!(st, st.owners, h2)
        save_mpi_checkpoint(two, st)
    end
    st = build(T, first(layouts), false)
    earlier = build(T, first(layouts), false)
    load_mpi_checkpoint!(earlier, two; repartition = true)
    load_mpi_checkpoint!(st, one; repartition = true)
    damaged!(T, st)
    for trial = 0:5
        setup = measure(() -> build(T, first(layouts), false), trial, :setup)
        measure(() -> load_mpi_checkpoint!(setup, one; repartition = true), trial, :restore)
        measure(() -> step!(setup, setup.owners, h2), trial, :step)
        measure(() -> implicit_em_diagnostics(setup), trial, :diagnostics)
        measure(
            () -> save_mpi_checkpoint(joinpath(destination, "continued-$mode-$ranks"), setup),
            trial,
            :save,
        )
        compare(setup, earlier, T, ranks == parse(Int, label))
        flush(stdout)
    end
end
@testset "History, costs and work on $ranks" begin
    for T in (Float64, Float32)
        run(T)
    end
end
