using HybridPlasmaPIC, LinearAlgebra, FFTW, Test
import MPI, PencilArrays, PencilFFTs
@assert VERSION ≥ v"1.13" && !MPI.Initialized()
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
const H = HybridPlasmaPIC
const P = Base.get_extension(H, :HybridPlasmaPICPencilFFTSExt)
println((; VERSION, threads = Threads.nthreads(), blas = BLAS.get_num_threads()))
function edge(T, shape, n, normal)
    g = FourierGrid(n, T.(n))
    tiny = nextfloat(zero(T))
    p = ParticleSet{3,T}(1; q = 1, m = normal ? floatmin(T) : tiny)
    p.weight[1] = 0
    ps = [p]
    h = normal ? T(256) : T(1 / 4)
    expected = normal ? h * eps(T) : h
    st = ImplicitEMPICStepper(g, shape, ps; c = 1, nonlinear_atol = 16eps(T), nonlinear_rtol = 0)
    fill!(st.fields.E[1], tiny)
    init!(st, ps)
    @test all(==(tiny), st.fields.E[1])
    b = P._pencil_stencil_block(ps, g, shape, Val(:periodic), map(x -> 1:x, n); anchored = nothing)
    block = fill((tiny, zero(T), zero(T)), b.size)
    stamp = CartesianIndices(ntuple(_ -> H.width(shape), 3))
    dst = ntuple(_ -> zeros(T, 1), 3)
    P._pencil_gather_population!(
        (dst,),
        (block,),
        b,
        p,
        g,
        shape,
        stamp,
        T,
        Val(:periodic),
        Val(:implicit),
        0,
    )
    raw = dst[1][1]
    P._pencil_gather_population!(
        (dst,),
        (block,),
        b,
        p,
        g,
        shape,
        stamp,
        T,
        Val(:periodic),
        Val(true),
        0,
    )
    exact = dst[1][1]
    @test exact == tiny
    step!(st, ps, h)
    @test all(==(tiny), st.fields.E[1])
    @test all(iszero, st.fields.J[1])
    got = p.v[1][1]
    println((;
        T,
        shape,
        n,
        normal,
        h,
        expected,
        got,
        raw,
        exact,
        report = st.last_report.velocity_residual,
    ))
    flush(stdout)
    @test raw == exact && got == expected
    return got == expected
end
for normal in (true, false), T in (Float32, Float64), shape in (TSC(), PCS(), CIC())
    edge(T, shape, (3, 3, 3), normal)
end
@assert !MPI.Initialized()
