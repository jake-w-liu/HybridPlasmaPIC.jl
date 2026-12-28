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
dir = joinpath(ARGS[2], "hist")
mkpath(dir)
function probe(name, st, defect)
    a = snapshot(st)
    try
        s = snapshot(step!(st))
        println((
            name = name,
            status = :accepted,
            residual = defect(a, s),
            report = get(s.ledger, :nonlinear, nothing),
        ))
        println((s.species[1].x, s.species[1].v, s.ledger.wall_impulse))
        if first(ARGS) == "write"
            serialize(joinpath(dir, name), s)
        end
    catch err
        println((name = name, status = :rejected, reason = err))
        @assert isequal(a, snapshot(st))
    end
    flush(stdout)
end
for rel in (false, true)
    b = 0x1p54
    y, z = 1 + 0x1p-27, b * (1 - ldexp(1.0, -27))
    p = population(1.0, 1.0, [2.0], (0.0, y, 1.0), 0.0)
    st = cuda_yee_pec_em_stepper(
        (4,),
        (4.0,),
        p;
        c = 2.5,
        dt = 0.125,
        B = (fill(b, 4), fill(z, 4)),
        implicit = CONTROL,
        relativistic = rel,
    )
    probe("rotation_$(rel)", st, (a, s) -> abs(BigFloat(y) * z - b) / 8)
end
for (name, ef, bf, c) in (("ampere", 0x1p55, 0.0, 0x1p-26), ("faraday", 1.0, 0x1p58, 1.0))
    p = population(0.0, 1.0, Float64[], (0.0, 0.0, 0.0), 0.0)
    st = cuda_yee_pec_em_stepper(
        (4,),
        (4.0,),
        p;
        c,
        dt = 0.125,
        E = ([0.0, ef, ef, ef, 0.0], zeros(5)),
        B = (zeros(4), fill(bf, 4)),
        implicit = (; CONTROL..., rtol = 0.0),
    )
    probe(
        name,
        st,
        (a, s) -> begin
            ey0, ey1 = BigFloat.(a.fields.E[2]), BigFloat.(s.fields.E[2])
            bz0, bz1 = BigFloat.(a.fields.B[2]), BigFloat.(s.fields.B[2])
            (
                ampere = maximum(abs, (ey1-ey0)[2:end-1] + c^2 / 16 * diff(bz0 + bz1)),
                faraday = maximum(abs, bz1 - bz0 + diff(ey0 + ey1) / 16),
            )
        end,
    )
end
for rel in (false, true)
    p = population(1.0, 1.0, [2.0], (1.0, 0.0, 0.0), 0.0)
    st = cuda_yee_pec_em_stepper(
        (4,),
        (4.0,),
        p;
        c = 2.5,
        dt = 0.125,
        left_electric = 0x1p-54,
        implicit = (; CONTROL..., rtol = 0.0, atol = 1e-20),
        relativistic = rel,
    )
    probe("shift_$(rel)", st, (a, s) -> 0x1p-57)
end
for (x, y) in ((prevfloat(1.5), nextfloat(1.5)), (nextfloat(1.5), prevfloat(1.5)))
    p = population(1.0, 1.0, [x], ((y - x) * 8, 0.0, 0.0), 1.0)
    st = cuda_yee_pec_em_stepper(
        (4,),
        (3.0,),
        p;
        dt = 0.125,
        left_electric = -1.0,
        implicit = (atol = 0.05, rtol = 0.0, max_iterations = 1),
    )
    probe(
        "split_$(x<y)",
        st,
        (a, s) -> abs(sum(BigFloat.(a.fields.E[1][2:3]) + BigFloat.(s.fields.E[1][2:3]))) / 32,
    )
end
for implicit in (nothing, CONTROL)
    p = population(0.0, 1.0, [floatmin(Float64)], (-ldexp(1.0, 60), 0.0, 0.0), 1.0)
    st = cuda_yee_pec_em_stepper((4,), (4.0,), p; dt = 0x1p-62, implicit)
    probe("hit_$(isnothing(implicit))", st, (a, s) -> BigFloat(floatmin(Float64)) / 0x1p60)
end
