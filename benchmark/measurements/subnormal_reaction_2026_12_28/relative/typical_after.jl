using HybridPlasmaPIC, SHA, Random, LinearAlgebra, FFTW, Serialization
LinearAlgebra.BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
println(VERSION, " ", Threads.nthreads(), " ", LinearAlgebra.BLAS.get_num_threads())
function typical(T)
    n = 65_536
    p = ParticleSet{1,T}(n; q = -1, m = 1)
    r = Xoshiro(1219)
    before = ntuple(i -> randn(r, T, n), 3)
    work = ntuple(i -> zeros(T, n), 3)
    seed = Xoshiro(6332)
    rng = copy(seed)
    function prepare()
        copy!(rng, seed)
        foreach(copyto!, p.v, before)
        nothing
    end
    function operation()
        collide_neutral_mcc!(
            p,
            T(0.125);
            nσ = T(1.25),
            T_n = T(0.4),
            m_n = T(4),
            u_n = (T(0.3), T(-0.2), T(0.1)),
            rng,
            work,
        )
        nothing
    end
    prepare()
    operation()
    prepare()
    allocation = @allocated operation()
    digest = bytes2hex(sha256(reinterpret(UInt8, vcat(p.v...))))
    next = rand(rng, UInt64)
    samples = map(1:35) do _
        prepare()
        @elapsed operation()
    end
    println(
        "$T ordinary SHA=$digest next_rng=$next alloc=$allocation median_ms=$(1000sort(samples)[18])",
    )
end
foreach(typical, (Float32, Float64))
