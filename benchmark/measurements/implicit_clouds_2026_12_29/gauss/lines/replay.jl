using HybridPlasmaPIC, Test, MPI, PencilArrays, PencilFFTs, Serialization, SHA
include(joinpath(pwd(), "test", "support", "pencil_fields.jl"))
const COMM = MPI.COMM_WORLD
const H = HybridPlasmaPIC
const SIZE = (3, 11, 3)
function check(T)
    create(layout) = distributed_implicit_empic(
        distributed_fourier_grid(SIZE, T.(SIZE); process_grid = layout),
        ParticleSet{3,T}[],
    )
    st = create((2, 1))
    init!(st, st.owners)
    level, direction = T === Float32 ? (T(91), 1) : (T(94), -1)
    value(k) = nextfloat(level, k * direction)
    sample(k, c) = c[3] == 0 ? (c[2] == 0 ? value(k) : level) : zero(T)
    paint(k) = fill_cells!(c -> sample(k, c), st.fields.E[2])
    paint(3)
    dir = MPI.bcast(RANK == 0 ? mktempdir() : "", 0, COMM)
    path = save_mpi_checkpoint(dir, st)
    saved = read(path)
    paint(5)
    @test_throws H._ImplicitEMTrialError save_mpi_checkpoint(dir, st)
    @test read(path) == saved && !st.busy
    @test_throws H._ImplicitEMTrialError step!(st, st.owners, T(1 / 8))
    @test largest_error(c -> sample(5, c), st.fields.E[2]) == 0 && st.step[] == 0 && !st.busy
    st.last_dt[] = T(Inf)
    st.time[] = T(NaN)
    st.step[] = -1
    load_mpi_checkpoint!(st, dir)
    @test iszero(st.time[]) && iszero(st.step[]) && iszero(st.last_dt[])
    @test largest_error(c -> sample(3, c), st.fields.E[2]) == 0
    other = create((1, 2))
    load_mpi_checkpoint!(other, dir; repartition = true)
    @test largest_error(c -> sample(3, c), other.fields.E[2]) == 0
    MPI.Barrier(COMM)
    if RANK == 0
        stored = deserialize(path)
        manifest = deserialize(IOBuffer(stored.payload))
        file = joinpath(dir, manifest.generation, first(manifest.rank_files))
        data = deserialize(file)
        data.fields.E[2][:, 1, 1] .= value(5)
        serialize(file, data)
        digest = bytes2hex(sha256(read(file)))
        edited = merge(manifest, (rank_sha256 = Base.setindex(manifest.rank_sha256, digest, 1),))
        io = IOBuffer()
        serialize(io, edited)
        payload = take!(io)
        serialize(path, merge(stored, (; payload, sha256 = bytes2hex(sha256(payload)))))
    end
    MPI.Barrier(COMM)
    for (model, repartition) in ((st, false), (other, true))
        @test_throws H._ImplicitEMTrialError load_mpi_checkpoint!(model, dir; repartition)
        @test largest_error(c -> sample(3, c), model.fields.E[2]) == 0 && !model.busy
        @test step!(model, model.owners, T(0)) === model
    end
    MPI.Barrier(COMM)
end
@testset "Damaged longitudinal field and rollback" begin
    check(Float32)
    check(Float64)
end
