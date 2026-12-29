using HybridPlasmaPIC, Test, MPI, PencilArrays, PencilFFTs, FFTW, LinearAlgebra
const H = HybridPlasmaPIC
include(joinpath(pwd(), "test", "support", "pencil_fields.jl"))
const COMM = MPI.COMM_WORLD
const passed = Bool[]
const ranks = MPI.Comm_size(COMM)
const grid = ranks == 2 ? (2, 1) : (ranks ÷ 2, 2)
global_peak(u) = MPI.Allreduce(u, MPI.MAX, COMM)
peak(V) = global_peak(maximum(a -> maximum(abs, a), V))
function trace(T, n, layout, axis, h, q)
    g = distributed_fourier_grid(n, T.(n); process_grid = layout)
    ps = ParticleSet{3,T}[]
    st = distributed_implicit_empic(g, ps; c = 2, nonlinear_rtol = 0, nonlinear_atol = 128eps(T))
    E = T(q) * T(2)^(precision(T) - 4)
    fill!(parent(st.fields.E[axis]), E)
    try
        init!(st, ps)
        err = global_peak(maximum(abs, parent(st.fields.E[axis]) .- E))
        w = st.work
        H._implicit_em_stage!(st, ps, h)
        raw = H._implicit_pic_residual!(w.residual, st, w.z)
        curl = peak(w.curlE)
        step!(st, ps, h)
        rep = st.last_report
        be = peak(map(parent, st.fields.B))
        ee = global_peak(maximum(abs, parent(st.fields.E[axis]) .- E))
        push!(
            passed,
            all(
                iszero,
                (
                    err,
                    curl,
                    be,
                    ee,
                    rep.magnetic_residual,
                    rep.linear_iterations,
                    rep.newton_iterations,
                ),
            ),
        )
        RANK == 0 && println(
            "pass ",
            (T, n, layout, axis, h, q),
            " raw ",
            (err, curl, raw),
            " final ",
            (be, ee, rep.magnetic_residual, rep.linear_iterations, rep.newton_iterations),
        )
    catch err
        push!(passed, false)
        RANK == 0 && println(
            "reject ",
            (T, n, layout, axis, h, q),
            " ",
            err isa ImplicitEMConvergenceError ?
            (err.reason, peak_local(st.work.curlE), st.work.linear_iterations) :
            sprint(showerror, err),
        )
    end
    flush(stdout)
end
peak_local(V) = maximum(a -> maximum(abs, a), V)
RANK == 0 && println(
    "Source ",
    pathof(H),
    " version ",
    VERSION,
    " size ",
    MPI.Comm_size(COMM),
    " threads ",
    Threads.nthreads(),
    " BLAS ",
    BLAS.get_num_threads(),
)
for T in (Float32, Float64)
    for n in ((7, 11, 3), (7, 7, 3), (11, 7, 3), (13, 7, 3), (17, 7, 3), (19, 7, 3), (23, 7, 3)),
        axis in (3,),
        q in (1.125, -1.25)

        trace(T, n, grid, axis, T(0.25), q)
    end
end
