using Test, HybridPlasmaPIC, Serialization, LinearAlgebra
import CUDA, MPI
CUDA.allowscalar(false)
@assert CUDA.functional() &&
        !MPI.Initialized() &&
        Threads.nthreads() == 1 &&
        BLAS.get_num_threads() == 1
println((VERSION, pathof(HybridPlasmaPIC), Base.pkgversion(CUDA), CUDA.name(CUDA.device())))
fname = joinpath(pwd(), "test", "device", "cuda_pec_midpoint.jl")
include_string(Main, first(split(read(fname, String), "# Split at exact cell-plane")), fname)
for (name, v, m, w, e, tol) in
    (("ratio", 0.0, 1.0, 0.0, 64.0, floatmin(Float64)), ("axial", 1.0, 0x1p100, 1.0, 0x1p55, 1e-13))
    p = population(1.0, m, [1.0], (v, 0.0, 0.0), w)
    st = cuda_yee_pec_em_stepper(
        (4,),
        (4.0,),
        p;
        dt = 0.125,
        left_electric = e,
        implicit = (atol = tol, rtol = 0.0, max_iterations = 2),
    )
    a = snapshot(st)
    try
        s = snapshot(step!(st))
        defect = maximum(
            abs,
            BigFloat.(s.fields.E[1]) - BigFloat.(a.fields.E[1]) + BigFloat.(s.last_impulse[1]),
        )
        println((
            name,
            status = :accepted,
            defect,
            report = s.ledger.nonlinear,
            x = s.species[1].x[1],
            vx = s.species[1].v[1],
        ))
        if first(ARGS) == "write"
            serialize(joinpath(ARGS[2], "hist", name), s)
        end
    catch e
        println((name, status = :rejected, reason = e))
        @assert isequal(a, snapshot(st))
    end
end
