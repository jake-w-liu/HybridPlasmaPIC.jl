include("verify.jl")
using LinearAlgebra, Random, Statistics, Serialization
include("src/test/support/TestSupport.jl")
using .TestSupport
BLAS.set_num_threads(1)
HybridPlasmaPIC.FFTW.set_num_threads(1)
const tag = get(ENV, "HPIC_MODE", "old")
const base = joinpath(@__DIR__, tag)
mkpath(base)
function sensor(reversed)
    g = FourierGrid((3,), (3.0f0,))
    n = 16384
    T = Float32
    e, i = ps = [ParticleSet{1,T}(n + 2; q, m = 1) for q in (-1, 1)]
    i.id .+= n + 2
    e.weight[1] = 2^24
    i.weight[reversed ? n + 1 : 1] = 2^24
    e.x[1][end] = i.x[1][end] = 1
    st = init!(
        IonizingElectrostaticPIC(
            g,
            ps;
            neutral_inventory = 4,
            cross_section = 64,
            E_iz = 0.25,
            rng = Xoshiro(77),
        ),
        ps,
    )
    initial_E = copy(st.inner.E[1])
    step!(st, ps, 1.0f0 / 32)
    d = electrostatic_diagnostics(st, ps)
    @show (;
        reversed,
        initial_E,
        electron = e.v[1][n+2],
        ion = i.v[1][n+2],
        events = d.last_ionization.events,
        stock = d.neutral_remaining,
        nextid = d.nextid,
    )
    if tag != "old" || !reversed
        @assert all(iszero, initial_E) && d.last_ionization.events == 0 && d.neutral_remaining == 4
    end
end
sensor(false)
sensor(true)
flush(stdout)
function ordinary(T, shape, dims::NTuple{D,Int}, n, kind) where {D}
    rng = Xoshiro(473)
    g = FourierGrid(dims, map(T, dims))
    e, i = ps = [ParticleSet{D,T}(n; q, m = (q == 1 ? 4 : 1)) for q in (-1, 1)]
    i.id .+= n
    for p in ps
        for d = 1:D
            rand!(rng, p.x[d])
            p.x[d] .*= T(dims[d])
        end
        for v in p.v
            randn!(rng, v)
        end
        p.weight .= T(prod(dims) / n)
    end
    if kind == :paired
        st = PairedEMPICStepper(
            g,
            ps;
            shape,
            pair_weight = 1 / 128,
            pair_capacity = 2048,
            pair_rate = 8192,
            c = 1,
            n_sub = 2,
            seed = 41,
            velocity = (1 / 4, -1 / 4, 0),
        )
        return st, ps
    end
    st = IonizingElectrostaticPIC(
        g,
        ps;
        shape,
        neutral_inventory = 32prod(dims),
        cross_section = 0.01,
        E_iz = 0.4,
        rng = Xoshiro(909),
    )
    return st, ps
end
diag(s::PairedEMPICStepper, p) = electromagnetic_diagnostics(s, p)
diag(s::IonizingElectrostaticPIC, p) = electrostatic_diagnostics(s, p)
function run(T, shape, n, kind, dims)
    id = join((T, string(nameof(typeof(shape))), n, kind, join(dims, "x")), "_")
    name = joinpath(base, id)
    factory() = ordinary(T, shape, dims, n, kind)
    st, ps = factory()
    init!(st, ps)
    dt = T(1 / 128)
    step!(st, ps, dt)
    GC.gc()
    samples = map(1:7) do k
        trial = @timed step!(st, ps, dt)
        (1e3trial.time, trial.bytes)
    end
    @show (;
        id,
        ms = median(first.(samples)),
        bytes = median(last.(samples)),
        n = [nparticles(p) for p in ps],
        rss = Sys.maxrss(),
    )
    save_checkpoint(name * ".raw", st, ps)
    archive_run(name * ".arc", st, ps; rng_seed = 41)
    state(s, p) = contents(saved_state(s, p), diag(s, p))
    saved = state(st, ps)
    step!(st, ps, T(1 / 64))
    following = state(st, ps)
    serialize(name * ".cmp", (saved, following))
    if tag != "old"
        pref = joinpath(@__DIR__, "old", id)
        old, after = deserialize(pref * ".cmp")
        @assert isempty(differences(saved, old))
        @assert isempty(differences(following, after))
        for (load, ext) in ((load_checkpoint!, ".raw"), (load_archive!, ".arc"))
            fresh, p = factory()
            load(fresh, p, pref * ext)
            @assert isempty(differences(state(fresh, p), old))
            step!(fresh, p, T(1 / 64))
            @assert isempty(differences(state(fresh, p), after))
        end
        println("Matched old diagnostics, RNG, fields and next state both formats for ", id)
    end
    flush(stdout)
end
for kind in (:ionizing, :paired)
    run(Float32, CIC(), 16384, kind, (128,))
    run(Float32, TSC(), 4096, kind, (16, 16))
    run(Float64, CIC(), 4096, kind, (128,))
end
@show Sys.maxrss()
