using HybridPlasmaPIC, Test, MPI, PencilArrays, PencilFFTs, LinearAlgebra
const H = HybridPlasmaPIC
include(joinpath(pwd(), "test", "support", "pencil_fields.jl"))
const COMM = MPI.COMM_WORLD
@assert startswith(pathof(H), pwd()) && VERSION >= v"1.13.0"
@assert Threads.nthreads() == LinearAlgebra.BLAS.get_num_threads() == 1
@assert MPI.Comm_size(COMM) == 2
p(x) = RANK == 0 && println(x)
p((VERSION, pathof(H), MPI.Comm_size(COMM), Threads.nthreads(), BLAS.get_num_threads()))
function compare(T, d, n)
    dims = ntuple(i -> i == d ? n : 3, 3)
    g = distributed_fourier_grid(dims, T.(dims); process_grid = d == 3 ? (1, 2) : (2, 1))
    ps = ParticleSet{3,T}[]
    st = distributed_implicit_empic(g, ps)
    init!(st, ps)
    e = st.fields.E[d]
    across = mod1(d + 1, 3)
    cases = accepted = extra = missing = 0
    for level in (68, 83, 91, 94, 96, 111, 113),
        marker in (0, -64, 128),
        side in (-1, 1),
        node in (0, n - 1),
        perturb in (0, 3, 5)

        u = T(level)
        a = nextfloat(u, side * perturb)
        fill_cells!(c -> c[across] == 0 ? (c[d] == node ? a : u) : T(marker), e)
        peak = abs(BigFloat(a) - BigFloat(u)) * big(pi) / (n * sinpi(1 / big(n)))
        pass = peak <= 256eps(T)
        measured = try
            isfinite(implicit_em_diagnostics(st).gauss)
        catch err
            err isa H._ImplicitEMTrialError || rethrow()
            false
        end
        cases += 1
        accepted += measured
        extra += measured && !pass
        missing += !measured && pass
    end
    p((; T, d, n, cases, accepted, extra, missing))
    @test cases == 252
    @test accepted - extra + missing == 168
    if !isempty(ARGS)
        @test iszero(extra) && iszero(missing)
    end
end
for T in (Float32, Float64), n in (7, 11), axis = 1:3
    compare(T, axis, n)
end
include("cost.jl")
