# Usage: Julia >=1.13 spectral.jl cpu|mpi before|after
module ImplicitCurrentProbe
using HybridPlasmaPIC, Serialization, Test
@assert VERSION >= v"1.13" && length(ARGS) == 2
@assert ARGS[1] in ("cpu", "mpi") && ARGS[2] in ("before", "after")
const PENCILS, PATCHED = ARGS[1] == "mpi", ARGS[2] == "after"
if PENCILS
    import MPI, PencilArrays, PencilFFTs
    ensure_mpi_initialized!()
    const COMM = MPI.COMM_WORLD
    const RANK, RANKS = Int(MPI.Comm_rank(COMM)), Int(MPI.Comm_size(COMM))
    @assert RANKS in (2, 4, 8)
    folder() = MPI.bcast(RANK == 0 ? mktempdir() : "", 0, COMM)
    finish() = MPI.Barrier(COMM)
else
    const RANK, RANKS = 0, 1
    folder() = mktempdir()
    finish() = nothing
end

function pair(T, D, shape, count)
    n = ntuple(_ -> 5, D)
    rows = [ParticleSet{D,T}(Int(RANK == 0); q, m = 1) for q in (-1, 1)]
    for p in rows
        fill!(p.v[3], T(0.5))
        fill!(p.weight, one(T))
    end
    if PENCILS
        g = distributed_fourier_grid(n, T.(n); process_grid = (2, RANKS ÷ 2))
        st = distributed_implicit_empic(g, rows; shape, n_sub = count)
    else
        st = ImplicitEMPICStepper(FourierGrid(n, T.(n)), shape, rows)
    end
    init!(st, rows), rows
end
save(path, st) = PENCILS ? save_mpi_checkpoint(path, st) : save_checkpoint(path, st, st.owners)
restore(st, path) = PENCILS ? load_mpi_checkpoint!(st, path) : load_checkpoint!(st, st.owners, path)

function inject!(f, x)
    fill!(parent(f.Jraw[3]), x)
    fill!(parent(f.J[3]), x)
end
function exercise(dir, T, D, shape, count)
    build() = pair(T, D, shape, count)
    st, rows = build()
    h = T(0.25)
    step!(st, rows, h)
    f, r = st.fields, st.last_report
    @test iszero(r.newton_iterations) && iszero(r.electric_residual)
    @test all(a -> all(iszero, parent(a)), (f.E..., f.B..., f.J..., f.Jraw...))
    @test iszero(r.delta_field) && all(iszero, r.defects)
    @test step!(st, rows, zero(T)) === st
    path = joinpath(dir, "valid-$T-$D-$(nameof(typeof(shape)))-$count")
    save(path, st)
    if !PENCILS
        damaged = deserialize(path)
        inject!(damaged.fields, 1)
        serialize(path * "-damaged", damaged)
        other, _ = build()
        if PATCHED
            @test_throws ArgumentError restore(other, path * "-damaged")
            @test other.step[] == 0
        else
            @test restore(other, path * "-damaged") === other
            @test other.step[] == 1
        end
    end
    # A constant current is divergence free. Changing just rank one's
    # y pencil would also be divergence free for a z-directed current.
    inject!(f, 1)
    if PATCHED
        @test_throws ArgumentError implicit_em_diagnostics(st)
        @test_throws ArgumentError step!(st, rows, zero(T))
        @test_throws ArgumentError step!(st, rows, h)
        @test_throws ArgumentError save(path, st)
        @test st.step[] == 1 && st.time[] == h && all(isone, parent(f.J[3]))
    else
        @test implicit_em_diagnostics(st).last_report.electric_residual == 0
        @test step!(st, rows, zero(T)) === st
        save(path * "-bad", st)
    end
    @test restore(st, path) === st
    @test step!(st, rows, h) === st
    @test st.step[] == 2 && iszero(st.last_report.electric_residual)
    if RANK == 0
        println((; T, D, shape, count, PATCHED, reported = r.electric_residual, actual = h / count))
        flush(stdout)
    end
end
@testset "A zero-field start limits the integrated corrected current" begin
    dir = folder()
    RANK == 0 && println((; VERSION, RANKS, package = pathof(HybridPlasmaPIC)))
    for T in (Float32, Float64),
        D in (PENCILS ? (3,) : (1, 2, 3)),
        shape in (CIC(), TSC(), PCS()),
        count in (PENCILS ? (1, 2) : (1,))

        exercise(dir, T, D, shape, count)
    end
    finish()
end
end
