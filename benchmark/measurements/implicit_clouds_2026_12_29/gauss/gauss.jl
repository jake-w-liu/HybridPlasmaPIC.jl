const decisions = Bool[]
@assert VERSION >= v"1.13" && Threads.nthreads() == 1
using HybridPlasmaPIC, Test, MPI, PencilArrays, PencilFFTs, LinearAlgebra
const H = HybridPlasmaPIC
@assert startswith(pathof(H), pwd())
include(joinpath(pwd(), "test", "support", "pencil_fields.jl"))
const COMM = MPI.COMM_WORLD
const RANKS = Int(MPI.Comm_size(COMM))
maxv(x, parallel) = parallel ? MPI.Allreduce(x, max, COMM) : x
function run(T, n, layout, axis, parallel)
    g = parallel ? distributed_fourier_grid(n, T.(n); process_grid = layout) : FourierGrid(n, T.(n))
    ps = ParticleSet{3,T}[]
    st =
        parallel ? distributed_implicit_empic(g, ps; c = 2) :
        ImplicitEMPICStepper(g, CIC(), ps; c = 2)
    for level in (T(1.125), T(576), T(4608), T(2)^(precision(T) - 4))
        fill!(parent(st.fields.E[axis]), level)
        ok = true
        try
            init!(st, ps)
        catch e
            e isa H._ImplicitEMTrialError || rethrow()
            ok = false
        end
        err = maxv(maximum(abs, st.work.divergence[1]), parallel)
        amp = maxv(maximum(abs, st.work.endpoint.E[axis] .- level), parallel)
        push!(decisions, ok && iszero(err) && iszero(amp))
        RANK == 0 && println((;
            T,
            n,
            layout,
            axis,
            parallel,
            level,
            ok,
            err,
            ratio = err / (256eps(T)),
            amp,
        ))
        flush(stdout)
    end
end
RANK == 0 && println((VERSION, pathof(H), RANKS, Threads.nthreads(), BLAS.get_num_threads()))
for T in (Float32, Float64),
    n in ((7, 11, 3), (3, 7, 11), (11, 3, 7)),
    parallel in (false, true),
    axis in (1, 2, 3)

    run(T, n, (2, 1), axis, parallel)
end
@test MPI.Allreduce(Int(length(decisions) == 144 && all(decisions)), min, COMM) == 1
