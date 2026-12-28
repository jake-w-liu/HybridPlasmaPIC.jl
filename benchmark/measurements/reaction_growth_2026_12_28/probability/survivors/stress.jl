include(joinpath(pwd(), "benchmark/measurements/reaction_growth_2026_12_28/begin.jl"))
include(joinpath(pwd(), "benchmark/source_restart.jl"))
using Statistics
function workload(n)
    g = FourierGrid((4,), (1.0,))
    e, i = pair(g, n + 1; speed = 0, q = 2^-60, charge = false)
    e.x[1] .= i.x[1] .= 1 / 8
    e.x[1][end] = 5 / 8
    i.x[1][end] = 7 / 8
    e.weight[1:n] .= i.weight[1:n] .= range(2n, step = -1, length = n) ./ (n^4)
    e.weight[end] = i.weight[end] = 1.0
    re = (rate = 4.0, policy = :unequal_weight, rng = Xoshiro(19), neutral_transport = :ballistic)
    ps = [e, i]
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = 0,
        E_iz = 0.125,
        cross_section = 0,
        recombination = re,
        rng = Xoshiro(20),
    )
    step!(init!(st, ps), ps, 1 / 16)
    @assert st.recombination.last.events == 0
    return st, ps
end
function check(st, saved)
    phase = saved.source
    H._ionizing_es_possible_draws(
        st.inner.g,
        st.recombination,
        phase,
        saved,
        phase.inner.species...,
    )
end
function stress(n)
    st, ps = workload(n)
    saved = deepcopy(H._checkpoint_state(st, ps))
    check(st, saved)
    measured = [(@timed check(st, saved)) for _ = 1:9]
    @assert same(saved, H._checkpoint_state(st, ps))
    ms = 1e3median(s.time for s in measured)
    bytes = minimum(s.bytes for s in measured)
    @show n ms bytes
    println("all ms ", [s.time * 1e3 for s in measured])
    flush(stdout)
    return ms
end
times = map(stress, 2 .^ (10:13))
@show times[3] / times[1] times[end] / times[1]
envcheck()
@assert times[3] <= 6times[1]
