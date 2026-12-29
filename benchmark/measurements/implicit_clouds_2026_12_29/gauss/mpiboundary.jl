const decisions = Bool[]
@assert VERSION >= v"1.13" && Threads.nthreads() == 1
using HybridPlasmaPIC, Test, MPI, PencilArrays, PencilFFTs, LinearAlgebra
const H = HybridPlasmaPIC
@assert startswith(pathof(H), pwd())
include(joinpath(pwd(), "test", "support", "pencil_fields.jl"))
const COMM = MPI.COMM_WORLD
globalpeak(v) = MPI.Allreduce(v, max, COMM)
function sample(T, n, axis)
    sz = ntuple(d -> d == axis ? n : 3, 3)
    layout = axis == 3 ? (1, 2) : (2, 1)
    grid = distributed_fourier_grid(sz, T.(sz); process_grid = layout)
    ps = ParticleSet{3,T}[]
    s = distributed_implicit_empic(grid, ps)
    init!(s, ps)
    a = s.fields.E[axis]
    tol = 256eps(T)
    peak = zero(T)
    for level in T.(64:127), sign in (-1, 1), node in (1, n ÷ 2 + 1, n)
        value = nextfloat(level, 5sign)
        expected = abs(BigFloat(value) - BigFloat(level)) * big(pi) / (n * sinpi(1 / big(n)))
        expected > tol * 1.1 || continue
        form(cell) = cell[axis] == node - 1 ? value : level
        fill_cells!(form, a)
        divergence!(s.fields.Jraw[1], s.fields.E, grid)
        peak = globalpeak(maximum(abs, parent(s.fields.Jraw[1])))
        fill!(parent(s.fields.Jraw[1]), zero(T))
        peak <= tol || continue
        admitted = true
        try
            step!(s, ps, zero(T))
            d = implicit_em_diagnostics(s)
            @assert d.gauss <= tol
        catch e
            e isa H._ImplicitEMTrialError || rethrow()
            admitted = false
        end
        push!(decisions, !admitted)
        RANK == 0 && println((;
            T,
            n,
            axis,
            layout,
            level,
            node,
            sign,
            peak,
            admitted,
            tol,
            ratio = Float64(expected / tol),
        ))
        flush(stdout)
        return
    end
    RANK == 0 && println("not found ", (T, n, axis))
end
RANK == 0 &&
    println((VERSION, pathof(H), MPI.Comm_size(COMM), Threads.nthreads(), BLAS.get_num_threads()))
for T in (Float32, Float64), n in (7, 11), axis in (2, 3, 1)
    sample(T, n, axis)
end
@test length(decisions) >= 10 && all(decisions)
