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
for rel in (false, true), b in (0x1p56, 0x1p58)
    y, z = 1 + 0x1p-27, b * (1 - ldexp(1.0, -27))
    w = 0x1p-60
    p = population(1.0, 1.0, [4 - 1 / 32], (0.5, y, 1.0), w)
    st = cuda_yee_pec_em_stepper(
        (4,),
        (4.0,),
        p;
        c = 2.5,
        dt = 0.125,
        B = (fill(b, 4), fill(z, 4)),
        left_electric = -w / 32,
        implicit = CONTROL,
        relativistic = rel,
    )
    before = snapshot(st)
    try
        s = snapshot(step!(st))
        g = rel ? inv(sqrt(1 - (big(0.5)^2 + big(y)^2 + 1) / 2.5^2)) : 1.0
        exact = g / 2 + (BigFloat(y) * z - b) * H / 2
        println((
            rel,
            b,
            status = :accepted,
            exact,
            reported = s.ledger.wall_impulse[2] / (2w),
            receipt = s.ledger.nonlinear,
            contacts = s.ledger.contacts,
        ))
        if first(ARGS) == "write"
            mkpath(joinpath(ARGS[2], "incidenthist"))
            serialize(joinpath(ARGS[2], "incidenthist", "$(rel)_$(b)"), s)
        end
    catch e
        println((rel, b, status = :rejected, reason = e))
        @assert isequal(before, snapshot(st))
    end
end
