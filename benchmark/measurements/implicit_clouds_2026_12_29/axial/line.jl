using HybridPlasmaPIC, LinearAlgebra
BLAS.set_num_threads(1)
const H = HybridPlasmaPIC
H.FFTW.set_num_threads(1)
const original = only(ARGS) == "original"
const changed = Ref(0)
const guide = Ref(0)
@show VERSION pathof(HybridPlasmaPIC)
@assert realpath(pkgdir(H)) == realpath(pwd()) && Threads.nthreads() == BLAS.get_num_threads() == 1
function invprobe(T, n, c, sel)
    st = ImplicitEMPICStepper(FourierGrid((n,), (T(8),)), CIC(), ParticleSet{1,T}[]; c)
    st.work.h = T(1 / 4)
    N = H._implicit_pic_right_preconditioner(st)
    z = zeros(T, 6n)
    a = T === Float32 ? 50 : 100
    by = sel == 1 ? 0 : 3n
    for i = 1:n
        z[by+i] = T(sinpi(2i / n) + 0.5) / 2
        z[3n-by+i] = T(2)^(-a)
    end
    out = mul!(similar(z), N, z)
    rhs = mul!(copy(z), N, copy(z))
    @assert rhs == out
    pe = maximum(abs, out[by+1:by+n] - z[by+1:by+n])
    me = maximum(abs, out[3n-by+1:4n-by] - z[3n-by+1:4n-by]) * T(2)^a
    if out != z
        changed[] += 1
    end
    println((; T, n, c, sel, ratio = N.ratio, pe, me))
end
function pulse(T, n, scale)
    m = 4
    p = n * m
    L = T(8)
    a = T.([(i - 0.5) * 8 / p for i = 1:p])
    rows = [ParticleSet{1,T}(p; q, m = 1) for q in (-1, 1)]
    for (j, ps) in enumerate(rows)
        ps.x[1] .= a
        ps.weight .= L / p
        ps.id .= (j - 1) * p .+ (1:p)
    end
    rows[1].v[1] .= 1 / 4 .+ (3 / 8) .* sinpi.(2 .* a ./ L)
    st = ImplicitEMPICStepper(
        FourierGrid((n,), (L,)),
        CIC(),
        rows;
        mobile = [true, false],
        c = 2,
        nonlinear_rtol = 0,
        nonlinear_atol = T === Float32 ? 64eps(T) : 1e-12,
    )
    seed = T(2)^(-scale)
    fill!(st.fields.B[1], seed)
    init!(st, rows)
    opening = copy(st.fields.B[1])
    step!(st, rows, T(1 / 4))
    B = st.fields.B[1]
    @assert all(==(seed), opening)
    if B != opening
        guide[] += 1
    end
    println((;
        T,
        n,
        seed,
        init = extrema(opening),
        B = extrema(B),
        rel = maximum(abs, B - opening) / seed,
        residual = st.last_report.magnetic_residual,
    ))
end
for T in (Float64, Float32)
    for c in (T(2), T(2)^(T === Float32 ? 28 : 57)), n in (7, 9, 17, 33), sel = 1:2
        invprobe(T, n, c, sel)
    end
    for n in (7, 9, 17, 33)
        pulse(T, n, T === Float32 ? 100 : 200)
    end
    flush(stdout)
end

@show original changed[] guide[] Sys.maxrss()
@assert original ? (changed[] > 0 && guide[] > 0) : (changed[] == guide[] == 0)
