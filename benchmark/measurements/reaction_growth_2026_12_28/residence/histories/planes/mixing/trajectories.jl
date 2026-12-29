using Random, FFTW, LinearAlgebra, Serialization, HybridPlasmaPIC, Test
FFTW.set_num_threads(1)
BLAS.set_num_threads(1)
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
@assert realpath(pwd()) == realpath(pkgdir(H)) && VERSION >= v"1.13"
println(
    "version=",
    VERSION,
    " threads=",
    Threads.nthreads(),
    " BLAS=",
    BLAS.get_num_threads(),
    " pkg=",
    pathof(H),
)
flush(stdout)
function fresh(k::Symbol, ::Type{T} = Float64; n = 32, seed = 301) where {T}
    g = FourierGrid((7,), (T(1.25),))
    r = Xoshiro(seed)
    s = map([(-1, 1), (1, 1836)]) do (q, m)
        a = ParticleSet{1,T}(n; q = q / 8, m)
        a.id .= (q < 0 ? 0 : n) .+ (1:n)
        a.weight .= 1 // 32
        a.x[1] .= rand(r, T, n) .* first(g.L)
        for d = 1:3
            a.v[d] .= T(q < 0 ? 0.64 : 0.016) .* randn(r, T, n)
        end
        a
    end
    U = (0.125, 0.017, -0.034)
    options = if k == :impact
        (;
            neutral_inventory = 6,
            neutral_velocity = U,
            impact_recoil = (neutral_mass = 1837, electron_fraction = 0.36),
        )
    elseif k == :exhaust
        (;
            neutral_inventory = 8,
            neutral_thermal_energy = 24,
            neutral_velocity = U,
            neutral_feed = (
                rate = 1.75,
                velocity = (-0.013, 0.001, -0.096),
                thermal_energy_per_neutral = 4,
            ),
            neutral_exhaust = 0.13,
        )
    elseif k == :cells
        (;
            neutral_cells = fill((inventory = 1.75, velocity = U), 7),
            neutral_cell_supply = fill(0.17, 7),
            neutral_cell_exhaust = fill(0.06, 7),
            neutral_cell_transport = :ballistic_periodic,
        )
    elseif k == :cellwarm
        (;
            neutral_cell_baths = [
                (inventory = 1.75 + j / 6, velocity = U, thermal_energy = 4.825) for j = 1:7
            ],
            neutral_cell_bath_transport = :ballistic_moments,
        )
    elseif k == :elastic
        (;
            neutral_inventory = 7,
            neutral_velocity = U,
            elastic_neutral = (
                inventory = 60,
                cross_section = 0.021,
                mass = 1837,
                velocity = (0.0, 0.0, 0.0),
                thermal_energy = 2.0,
                rng = Xoshiro(555),
            ),
            recombination = (rate = 0.107, weight = 1 // 32, rng = Xoshiro(702)),
        )
    elseif k == :recycle
        (;
            neutral_inventory = 0,
            recombination = (
                rate = 0.36,
                policy = :unequal_weight,
                rng = Xoshiro(501),
                neutral_transport = :ballistic,
            ),
            reuse_products = :ballistic_residence,
            residence_budget = 4096,
        )
    else
        (; neutral_inventory = 7, neutral_velocity = U)
    end
    st = IonizingElectrostaticPIC(
        g,
        s;
        cross_section = k == :recycle ? 1.8 : 0.018,
        E_iz = 0.2625,
        rng = Xoshiro(97),
        options...,
    )
    init!(st, s)
    st, s
end
function signature(st, s)
    rng = r -> ntuple(i -> getfield(r, i), 5)
    (
        map(p -> deepcopy((p.x, p.v, p.weight, p.id, p.tag)), s),
        deepcopy((st.inner.E, st.inner.ne)),
        rng(st.rng),
        st.elastic === nothing ? () : rng(st.elastic.rng),
        st.recombination === nothing ? () : rng(st.recombination.rng),
        electrostatic_diagnostics(st, s),
    )
end
interval(T, j) = T((11 + (j % 8)) / 1024)
function check(k, T = Float64; count = 384)
    path = joinpath(ARGS[1], string("history-", k, "-", T))
    st, s = fresh(k, T)
    init = s[1].weight[1] * length(s[1].id)
    for j = 1:count
        step!(st, s, interval(T, j))
        @assert length(unique([s[1].id; s[2].id])) == sum(p -> length(p.id), s)
        @assert st.nextid == st.initial_nextid + 2st.total.events
        @assert sum(Q, s[1].weight; init = Q(0)) == sum(Q, s[2].weight; init = Q(0))
        if j in (1, 2, 3, 4, 5, 8, 16, 24, 45, 98, 142, 191, 254, 311, count) ||
           (j < 80 && st.last.events > 0)
            save_checkpoint(path * ".bin", st, s)
            if j == count
                archive_run(path * ".arc", st, s; rng_seed = 97)
            end
            electrostatic_diagnostics(st, s)
        end
    end
    println(
        "history=",
        k,
        " ",
        T,
        " step=",
        st.step,
        " births=",
        st.total.events,
        " retired=",
        st.recombination === nothing ? 0 : length(st.recombination.events),
        " threads=",
        Threads.nthreads(),
        " RSSmax=",
        Sys.maxrss(),
    )
    flush(stdout)
    ref = signature(st, s)
    for j = (count+1):(count+13)
        step!(st, s, interval(T, j))
    end
    nextref = signature(st, s)
    for (load, file) in ((load_checkpoint!, path * ".bin"), (load_archive!, path * ".arc"))
        other, v = fresh(k, T)
        load(other, v, file)
        @assert isequal(ref, signature(other, v))
        for j = (count+1):(count+13)
            step!(other, v, interval(T, j))
        end
        @assert isequal(nextref, signature(other, v))
    end
    serialize(path * ".sig", (ref, nextref))
    println("passed ", path, " raw and archive continuation")
    flush(stdout)
end
