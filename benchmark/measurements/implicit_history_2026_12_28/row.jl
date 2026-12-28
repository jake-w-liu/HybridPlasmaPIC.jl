using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const mpi = !isempty(ARGS) && ARGS[1] == "mpi"
if mpi
    using MPI, PencilArrays, PencilFFTs
    ensure_mpi_initialized!()
    const comm = MPI.COMM_WORLD
end
const root = !mpi || MPI.Comm_rank(comm) == 0
if root
    println("julia ", VERSION, " ", pathof(HybridPlasmaPIC), " threads ", Threads.nthreads())
end
function checkrow(T, kind)
    q = kind == :vanish ? T(2)^(T === Float32 ? -108 : -1000) : one(T)
    field = kind == :vanish ? T(2)^(T === Float32 ? 50 : 140) : zero(T)
    threshold = T(64) * eps(T)
    target = kind == :default ? threshold / (1 - sqrt(eps(T))) : threshold
    opts =
        kind == :default ? (;) : kind == :vanish ? (; nonlinear_atol = 0) : (; nonlinear_rtol = 0)
    h = kind == :vanish ? one(T) : nextfloat(one(T))
    weight = kind == :vanish ? one(T) : prevfloat(target)
    n = mpi ? (3, 3, 3) : (3,)
    grid = mpi ? distributed_fourier_grid(n, T.(n); process_grid = (2, 1)) : FourierGrid(n, T.(n))
    ps = [ParticleSet{length(n),T}(root ? prod(n) : 0; q = a, m = one(T)) for a in (q, -q)]
    for p in ps
        for (i, I) in enumerate(CartesianIndices(n)), d in eachindex(n)
            root && (p.x[d][i] = I[d] - 1)
        end
        fill!(p.weight, weight)
        fill!(p.v[3], one(T))
    end
    fill!(ps[1].v[2], 1)
    st =
        mpi ? distributed_implicit_empic(grid, ps; opts...) :
        ImplicitEMPICStepper(grid, CIC(), ps; opts...)
    fill!(parent(st.fields.E[3]), field)
    init!(st, ps)
    try
        step!(st, ps, h)
        r = st.last_report
        J = parent(st.fields.J[2])
        peakJ = mpi ? MPI.Allreduce(maximum(abs, J), max, comm) : maximum(abs, J)
        @assert all(iszero, parent(st.fields.E[2]))
        @assert all(iszero, parent(st.fields.B[1])) &&
                all(iszero, parent(st.fields.B[2])) &&
                all(iszero, parent(st.fields.B[3]))
        Q = Rational{BigInt}
        exact = Q(h) * Q(peakJ) / Q(r.scales[2])
        root && println((;
            T,
            kind,
            h,
            q,
            weight,
            peakJ,
            report = r.electric_residual,
            tolerance = r.tolerance,
            overshoot = exact > Q(r.tolerance),
            positive = exact > 0,
            exact = BigFloat(exact),
            iterations = r.newton_iterations,
        ))
    catch err
        root && println((;
            T,
            kind,
            reason = err isa H.ImplicitEMConvergenceError ? err.reason : sprint(showerror, err),
            step = st.step[],
        ))
    end
    root && flush(stdout)
end
for T in (Float64, Float32), kind in (:above, :default, :vanish)
    checkrow(T, kind)
end
root && println("peak=", Sys.maxrss())
