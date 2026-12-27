using HybridPlasmaPIC, Test, Statistics, LinearAlgebra, Random
const H = HybridPlasmaPIC
BLAS.set_num_threads(1)
H.FFTW.set_num_threads(1)
@assert Threads.nthreads() == 1
println((; julia = VERSION, cpu = Sys.CPU_NAME))

function experiment(T, model, axis)
    g = FourierGrid((3,), (T(3),))
    e, i = [ParticleSet{1,T}(3; q, m = 1) for q in (-1, 1)]
    e.weight .= T[ldexp(one(T), precision(T)), 1, 1]
    i.weight .= reverse(e.weight)
    i.id .= 4:6
    for ps in (e, i)
        ps.v[axis] .= one(T)
    end
    species = [e, i]
    h = T(1 / 32)
    if model === :implicit
        st = init!(ImplicitEMPICStepper(g, CIC(), species; c = 2), species)
        @test iszero(st.fields.rho_np1) && all(iszero, st.fields.E)
        step!(st, species, h)
        a = st.fields
        current, electric = a.J, a.E
    else
        solver = model === :planar ? EMPIC1D : EMPIC
        st = init_empic!(solver(g, species; c = 2), species)
        @test iszero(st.rho_np1)
        step_empic!(st, species, h)
        current, electric = model === :planar ? ((st.Jx, st.Jy), (st.Ex, st.Ey)) : (st.J, st.E)
    end
    J = maximum(a -> maximum(abs, a), current)
    E = maximum(a -> maximum(abs, a), electric)
    println((; T, model, axis, J, E))
    @test iszero(E) && iszero(J)
end

function bench(T, dims::NTuple{D,Int}, shape, heavy) where {D}
    g = FourierGrid(dims, T.(dims))
    n = 16384
    rng = Xoshiro(432)
    ps = [ParticleSet{D,T}(n; q, m = 1) for q in (-1, 1)]
    for pop in ps
        for d = 1:D
            pop.x[d] .= T(dims[d]) .* rand(rng, T, n)
        end
        for c = 1:3
            randn!(rng, pop.v[c])
        end
        pop.weight .= T(prod(dims) / n)
        if heavy
            pop.weight[1] = ldexp(one(T), precision(T) + 10)
            foreach(x -> x[1] = 0, pop.x)
            foreach(v -> v[1] = 1, pop.v)
        end
    end
    ps[2].id .= (n+1):2n
    st = init_empic!(EMPIC(g, ps; shape, c = 20), ps)
    work = H._empic_collection(st)
    for (mid, pop) in zip(work.midpoints, work.staged)
        foreach(copyto!, mid, pop.x)
    end
    run!() = H._empic_collection_current!(work.stage, work)
    foreach(_ -> run!(), 1:3)
    GC.gc()
    bytes = @allocated run!()
    trials = map(1:7) do _
        time = @elapsed for _ = 1:4
            run!()
        end
        250000time
    end
    j = run!()
    println((;
        T,
        dims,
        shape,
        n,
        heavy,
        bytes,
        us = median(trials),
        trials,
        sample = map(first, j),
    ))
    @test all(a -> all(isfinite, a), j)
    # The heavy terms are equal with opposite signs. At the first site,
    # evaluate the remaining linear shape with exact represented factors.
    if heavy && shape isa CIC
        Q = Rational{BigInt}
        expected = ntuple(3) do c
            ref = sum(ps) do pop
                sum(2:n) do i
                    w = map(pop.x, dims) do x, L
                        q = min(x[i], L - x[i])
                        q >= 1 ? zero(Q) : Q(1 - q)
                    end
                    Q(pop.q) * Q(pop.weight[i]) * Q(pop.v[c][i]) * prod(w)
                end
            end
            T(ref)
        end
        println((; T, D, expected))
        @test map(first, j) == expected
    end
    flush(stdout)
end

@testset "Signed midpoint current" begin
    for T in (Float32, Float64), dims in ((128,), (16, 16), (8, 8, 8)), heavy in (false, true)
        bench(T, dims, CIC(), heavy)
    end
    for T in (Float32, Float64), model in (:implicit, :general, :planar), axis = 1:2
        @testset "$T $model $axis" experiment(T, model, axis)
    end
end
