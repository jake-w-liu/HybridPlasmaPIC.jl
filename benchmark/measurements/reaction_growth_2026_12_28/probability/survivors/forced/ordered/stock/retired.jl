using HybridPlasmaPIC, FFTW, LinearAlgebra, Statistics, Random, Serialization
const H = HybridPlasmaPIC
FFTW.set_num_threads(1)
@assert VERSION == v"1.13.5" && startswith(pathof(H), pwd())
@assert Threads.nthreads() == 1 == BLAS.get_num_threads() == FFTW.get_num_threads()
include(joinpath(pwd(), "benchmark/source_restart.jl"))
@show VERSION pathof(H) Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
function case(n)
    # Cell 1 hosts n cold atoms. The hot atom forms in cell 3. A
    # positive-speed unpaired ion comes through the wrap only on step 3.
    g = FourierGrid((8,), (1.0,))
    p = map(((-1, 1), (1, 4))) do (s, m)
        a = ParticleSet{1,Float64}(2n + 2; q = s * 2.0^-60, m)
        a.weight .= 1
        a.x[1][1] = 5 / 16
        a.v[2][1] = 2^20
        a.x[1][2:n+1] .= 1 / 16
        a.x[1][n+2] = s < 0 ? 1 / 16 : 25 / 32
        a.v[1][n+2] = s < 0 ? 0 : 3 / 2
        a.x[1][n+3:end] .= s < 0 ? 3 / 16 : 9 / 16
        a.v[2][n+3:end] .= s < 0 ? 1 / 4 : 0
        a.id .= (s < 0 ? 0 : 2n + 2) .+ (1:2n+2)
        a
    end
    ps = collect(p)
    rec =
        (rate = 2.0^20, policy = :unequal_weight, rng = Xoshiro(81), neutral_transport = :ballistic)
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = 0,
        cross_section = 1.0,
        E_iz = 1 / 8,
        recombination = rec,
        reuse_products = true,
        rng = Xoshiro(80),
    )
    init!(st, ps)
    step!(st, ps, 1 / 16)
    @assert st.last.events == 0 && st.recombination.last.events == n + 1
    step!(st, ps, 1 / 16)
    @assert st.last.events == 1 && only(st.product_stock.uses).product == 1
    step!(st, ps, 1 / 16)
    @assert st.last.events == 0 && st.recombination.last.events == 2
    @assert length(ps[1].id) == n && all(v -> maximum(abs, v) < 1 / 2, ps[1].v)
    @assert st.product_stock.available[1] == 0
    return st, ps
end
function inspect(n)
    st, ps = case(n)
    rec = deepcopy(H._checkpoint_state(st, ps))
    function verify()
        q, forced = H._ionizing_es_replay_products(st, rec.source, rec)
        H._ionizing_es_check_survivors(
            nothing,
            rec.source.inner.species[1],
            (n+1):n,
            nothing,
            nothing,
            "neutral product",
            forced,
        )
        return q
    end
    H._validate_checkpoint_state(rec, st)
    verify()
    costs = [(@timed verify()) for i = 1:9]
    @assert same(rec, H._checkpoint_state(st, ps))
    ms = median(c.time for c in costs) * 1000
    println((;
        n,
        ms,
        bytes = minimum(c.bytes for c in costs),
        samples_ms = [c.time * 1000 for c in costs],
        gcs = [c.gctime * 1000 for c in costs],
    ))
    flush(stdout)
    ms
end
times = map(inspect, (32, 64, 128))
@show Sys.maxrss() times[3] / times[1]
@assert times[3] <= 6times[1]
