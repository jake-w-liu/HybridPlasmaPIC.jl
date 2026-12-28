using SHA
function edit_rank_files!(path, dir, mode)
    env = deserialize(path)
    man = deserialize(IOBuffer(env.payload))
    sha = collect(man.rank_sha256)
    for i in eachindex(sha)
        name = joinpath(dir, man.generation, man.rank_files[i])
        state = deserialize(name)
        if mode == :field
            i == 2 && (state.fields.E[1] .+= 32)
        else
            foreach(a -> fill!(a, 0), state.fields.Jraw)
        end
        serialize(name, state)
        sha[i] = bytes2hex(sha256(read(name)))
    end
    io = IOBuffer()
    serialize(io, merge(man, (; rank_sha256 = Tuple(sha))))
    payload = take!(io)
    serialize(path, merge(env, (; payload, sha256 = bytes2hex(sha256(payload)))))
end
function verify_damaged()
    st = build(Float64, (2, 1), true)
    init!(st, st.owners)
    step!(st, st.owners, h)
    before = digest(st)
    @test !iszero(st.last_report.raw_work)
    for (mode, expect) in (
        (:current, "current differs from the reported grid work"),
        (:field, "opening field energy"),
    )
        dir = MPI.bcast(root ? mktempdir() : "", 0, comm)
        path = save_mpi_checkpoint(dir, st)
        root && edit_rank_files!(path, dir, mode)
        MPI.Barrier(comm)
        result = try
            load_mpi_checkpoint!(st, dir)
            "accepted"
        catch err
            sprint(showerror, err)
        end
        @test occursin(expect, result)
        @test isequal(before, digest(st))
        root && println((; mode, result))
    end
end
@testset "Checksummed but impossible fields and work" verify_damaged()
