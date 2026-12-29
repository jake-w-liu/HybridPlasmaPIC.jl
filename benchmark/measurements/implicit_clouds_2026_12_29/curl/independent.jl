using HybridPlasmaPIC, Test, MPI, PencilArrays, PencilFFTs, LinearAlgebra
const H = HybridPlasmaPIC
include(joinpath(pwd(), "test", "support", "pencil_fields.jl"))
const COMM = MPI.COMM_WORLD
const RANKS = Int(MPI.Comm_size(COMM))
@assert RANKS in (2, 4, 8) && VERSION >= v"1.13" && startswith(pathof(H), pwd())
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
const layout = RANKS == 2 ? (2, 1) : (RANKS ÷ 2, 2)
const records = Bool[]
global_peak(u) = MPI.Allreduce(u, MPI.MAX, COMM)
function whole(a)
    v = PencilArrays.global_view(a)
    out = zeros(eltype(a), (7, 11, 3))
    for I in CartesianIndices(v)
        out[I] = v[I]
    end
    MPI.Allreduce!(out, MPI.SUM, COMM)
end
# Odd trigonometric cardinal derivative d_j at grid point i. Subtract
# the constant part first. This is independent of FFT plans and poses.
function partial(a, I, d)
    n = size(a, d)
    p = big(pi)
    acc = zero(BigFloat)
    for j = 1:n
        i = I[d] - j
        i == 0 && continue
        k = Base.setindex(Tuple(I), j, d)
        acc += (-1)^abs(i) * p / n / sinpi(BigFloat(i) / n) * (a[k...] - a[I])
    end
    acc
end
function curl(a, d, I)
    j, k = mod1(d + 1, 3), mod1(d + 2, 3)
    partial(a[k], I, j) - partial(a[j], I, k)
end
function residual(st, vacE, vacB, openingE, openingB, h)
    E = map(a -> BigFloat.(a), vacE)
    B = map(a -> BigFloat.(a), vacB)
    Em = map((a, b) -> (a .+ b) ./ 2, E, openingE)
    Bm = map((a, b) -> (a .+ b) ./ 2, B, openingB)
    re = rb = zero(BigFloat)
    for d = 1:3, I in CartesianIndices(E[1])
        re = max(re, abs(E[d][I] - openingE[d][I] - h * BigFloat(st.c)^2 * curl(Bm, d, I)))
        rb = max(rb, abs(B[d][I] - openingB[d][I] + h * curl(Em, d, I)))
    end
    return Float64(re), Float64(rb)
end
RANK == 0 && println((VERSION, pathof(H), RANKS, Threads.nthreads(), BLAS.get_num_threads()))
function guard(T, magnetic)
    n = (7, 11, 3)
    g = distributed_fourier_grid(n, T.(n); process_grid = layout)
    ps = ParticleSet{3,T}[]
    s = distributed_implicit_empic(g, ps; c = 2, nonlinear_rtol = 0, nonlinear_atol = 128eps(T))
    p = ImplicitEMPICStepper(
        FourierGrid(n, T.(n)),
        CIC(),
        ps;
        c = 2,
        nonlinear_rtol = 0,
        nonlinear_atol = 128eps(T),
    )
    level = T(T === Float32 ? 4608 : 2304) / (magnetic ? 4 : 1)
    h = T(1 / 4)
    for model in (s, p)
        fill!(parent((magnetic ? model.fields.B : model.fields.E)[3]), level)
        init!(model, ps)
    end
    e = map(whole, s.fields.E)
    b = map(whole, s.fields.B)
    @assert e == p.fields.E && b == p.fields.B
    step!(s, ps, h)
    step!(p, ps, h)
    eh = map(whole, s.fields.E)
    bh = map(whole, s.fields.B)
    if RANK == 0
        re, rb = residual(s, eh, bh, e, b, h)
        report = s.last_report
        defect = magnetic ? re : rb
        receipt = magnetic ? report.electric_residual : report.magnetic_residual
        println((;
            T,
            magnetic,
            level,
            defect,
            receipt,
            tolerance = report.tolerance,
            ratio = defect / report.tolerance,
            serial = p.last_report.initial_residual,
            steady = eh == e && bh == b,
            same_as_serial = eh == p.fields.E && bh == p.fields.B,
        ))
        push!(
            records,
            defect <= report.tolerance &&
                iszero(defect) &&
                iszero(receipt) &&
                eh == e &&
                bh == b &&
                eh == p.fields.E &&
                bh == p.fields.B,
        )
        flush(stdout)
    end
end
setprecision(BigFloat, 256) do
    for T in (Float32, Float64), magnetic in (false, true)
        guard(T, magnetic)
    end
end
module High
include("uniform.jl")
end
stable =
    RANK != 0 ||
    (length(records) == 4 && all(records) && length(High.passed) == 28 && all(High.passed))
@test MPI.Allreduce(Int(stable), min, COMM) == 1
