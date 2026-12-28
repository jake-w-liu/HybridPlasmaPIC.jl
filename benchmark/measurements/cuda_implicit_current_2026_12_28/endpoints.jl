using HybridPlasmaPIC, Test, LinearAlgebra, Serialization
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA GPU required")
CUDA.allowscalar(false)
LinearAlgebra.BLAS.set_num_threads(1)
include(joinpath(pwd(), "test", "device", "support", "cuda_implicit_yee_em.jl"))
println((
    VERSION,
    Threads.nthreads(),
    LinearAlgebra.BLAS.get_num_threads(),
    Base.pkgversion(CUDA),
    CUDA.name(CUDA.device()),
))
flush(stdout)
function gauss(which)
    den = 1.1
    dx = 0.625
    tol = which ? 1e-23 : 1e-13
    p = resident(ParticleSet{1,Float64}(0; q = 1, m = 1))
    st = cuda_implicit_yee_em_stepper(
        (8,),
        (8dx,),
        p;
        dt = 0.125,
        atol = tol,
        rtol = tol,
        background_charge = device(den .* (-1.0) .^ (0:7)),
    )
    try
        b = snapshot(step!(init!(st)))
        defect = maximum(
            abs,
            BigFloat.(b.fields.E[1]) - circshift(BigFloat.(b.fields.E[1]), 1) -
            BigFloat.(b.fields.rho) * dx,
        )
        println(
            "gauss ",
            (;
                tol,
                accepted = true,
                reported = b.latest.gauss,
                defect,
                ratio = Float64(defect / (2tol)),
            ),
        )
    catch e
        println("gauss ", (; tol, accepted = false, e, st.initialized))
    end
    flush(stdout)
end
function mid(mode, lim, B0, E0)
    h = 0x1p-24
    p = ParticleSet{1,Float64}(1; q = 1 / h, m = 1)
    p.x[1][1] = 2.5
    p.v[2][1] = p.v[3][1] = 1.0
    p.weight[1] = 0.0
    ey = E0 .* [1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 1.0]
    ex, ez = zeros(8), zeros(8)
    by, bz = fill(B0, 8), fill(B0, 8)
    st = init!(
        cuda_implicit_yee_em_stepper(
            (8,),
            (8.0,),
            resident(p);
            dt = h,
            c = 3.0,
            E = map(device, (ex, ey, ez)),
            B = map(device, (zeros(8), by, bz)),
            max_iterations = 1,
            kinematics = mode,
            max_crossings = lim,
        ),
    )
    a = snapshot(st)
    try
        b = snapshot(step!(st))
        midB = (BigFloat.(a.fields.B[3]) + BigFloat.(b.fields.B[3])) ./ 2
        midBy = (BigFloat.(a.fields.B[2]) + BigFloat.(b.fields.B[2])) ./ 2
        vx = b.species[1].v[1][1]
        d = midB - midBy
        u = mode == :relativistic ? inv(sqrt(1 + 2 / BigFloat(9))) : 1.0
        defect = abs((d[2] + 6d[3] + d[4]) * u / 8 - vx)
        println(
            "mid ",
            (;
                mode,
                lim,
                B0,
                E0,
                accepted = true,
                actual_step = b.fields.B[3][3] - B0,
                reported = b.latest.velocity_residual,
                defect,
                ratio = Float64(defect / 1.01e-11),
            ),
        )
    catch e
        println(
            "mid ",
            (; mode, lim, B0, E0, accepted = false, e, rollback = isequal(a, snapshot(st))),
        )
    end
    flush(stdout)
end
for strict in (false, true)
    gauss(strict)
end
for mode in (:nonrelativistic, :relativistic), lim in (0, 8), E in (0.0, 2.0)
    mid(mode, lim, 0x1p30, E)
end
function defaultgauss()
    den = 1.2307692307816616
    dx = 0.8125
    mean = 0x1p17
    p = resident(ParticleSet{1,Float64}(0; q = 1, m = 1))
    st = cuda_implicit_yee_em_stepper(
        (8,),
        (8dx,),
        p;
        dt = 0.125,
        mean_electric_x = mean,
        background_charge = device(den .* (-1.0) .^ (0:7)),
    )
    try
        b = snapshot(step!(init!(st)))
        defect = maximum(
            abs,
            BigFloat.(b.fields.E[1]) - circshift(BigFloat.(b.fields.E[1]), 1) -
            BigFloat.(b.fields.rho) * dx,
        )
        limit = BigFloat(1e-13) + BigFloat(1e-11) * den * dx
        println(
            "defaultgauss ",
            (; accepted = true, reported = b.latest.gauss, defect, ratio = Float64(defect / limit)),
        )
    catch e
        println("defaultgauss ", (; accepted = false, e, st.initialized))
    end
    flush(stdout)
end
defaultgauss()
