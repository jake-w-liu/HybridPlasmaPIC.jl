using HybridPlasmaPIC, LinearAlgebra, Random, FFTW, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
LinearAlgebra.BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(H)
function fresh(T, vel, gas; cross = 0, stock = 0, binding = 0)
    g = FourierGrid((2,), (one(T),))
    ps = map([(-1, 1), (1, 4)]) do (q, m)
        a = ParticleSet{1,T}(length(vel); q, m)
        a.id .= (q < 0 ? 0 : length(vel)) .+ (1:length(vel))
        a.weight .= 1
        a.x[1] .= (1:length(vel)) ./ T(4)
        q < 0 && foreach(c -> a.v[c] .= getindex.(vel, c), 1:3)
        a
    end
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = stock,
        cross_section = cross,
        E_iz = binding,
        rng = Xoshiro(888),
        elastic_neutral = gas,
    )
    return init!(st, ps), ps
end
function reference(T, seed)
    rng = Xoshiro(seed)
    ntuple(i -> randn(rng, T), 3)
    draw = rand(rng, T)
    turn1, turn2 = rand(rng, T), rand(rng, T)
    cosine = 2big(turn1) - 1
    s, c = sincospi(2big(turn2))
    r = sqrt(1 - cosine^2)
    dir = (r * c, r * s, cosine)
    incoming = ntuple(i -> zero(T), 3)
    partner = T.(-1 .* dir)
    speed = sqrt(sum(abs2, big.(partner)))
    expected = T.((big.(partner) .+ speed .* dir) ./ 2)
    return (; incoming, partner, expected, rng, draw, turn1, turn2)
end
function verify_cancellation(T, seed)
    ref = reference(T, seed)
    gas = (; nσ = 64, mass = 1, velocity = ref.partner, rng = Xoshiro(seed))
    binding = seed == 2 ? eps(T)^2 / 16 : eps(T)^2 / T(2^20)
    expected = sum(x -> Q(x)^2, ref.expected) / 2 > Q(binding)
    pair = fresh(T, [ref.incoming], gas; stock = 1, cross = 2^18 / eps(T), binding)
    st, ps = pair
    step!(st, ps, one(T))
    @assert st.elastic.rng == ref.rng
    H._validate_checkpoint_state(H._checkpoint_state(st, ps), st)
    actual = st.last.events > 0
    println(
        "cancellation type=$T seed=$seed expected=$expected actual=$actual expectedK=$(sum(abs2,ref.expected)/2) actualK=$(T(-st.elastic.last.bath_energy)) E_iz=$binding nextid=$(st.nextid)",
    )
end
function zero_draw(T; mode = :prescribed, sign = 1, split = false)
    q = nextfloat(zero(T))
    v = (zero(T), T(1 / 2), zero(T))
    u = (zero(T), -T(sign) * eps(T) / 8, zero(T))
    if sign < 0
        u = (zero(T), eps(T) / 16, zero(T))
    end
    if split
        v = (zero(T), T(5 / 8), zero(T))
        u = (zero(T), eps(T) / 4, zero(T))
    end
    rng = Xoshiro(1, 0, 1, 0)
    samples = copy(rng)
    ntuple(i -> randn(samples, T), 3)
    @assert iszero(rand(samples, T))
    law =
        mode == :prescribed ? (; nσ = q) :
        (; inventory = T(1.25), cross_section = q, thermal_energy = 0)
    gas = (; law..., mass = 1, velocity = u, rng)
    rate = mode == :prescribed ? Q(q) : Q(q) * 5 // 4
    dt = split ? T(4 / 5) : one(T)
    exact = rate^2 * sum(abs2, Q.(v) .- Q.(u)) * Q(dt)^2 > Q(q)^2 / 4
    pair = fresh(T, [v], gas)
    st, ps = pair
    step!(st, ps, dt)
    actual = map(first, ps[1].v) != v
    saved = H._checkpoint_state(st, ps)
    H._validate_checkpoint_state(saved, st)
    println(
        "drift type=$T mode=$mode split=$split sign=$sign expected=$exact actual=$actual policy=$(saved.source_policy)",
    )
end
function damaged(T; mode = :prescribed)
    law =
        mode == :prescribed ? (; nσ = 64) :
        (; inventory = 128, cross_section = 0.5, thermal_energy = 0)
    gas = (; law..., mass = 2, velocity = (0, 0, 0), rng = Xoshiro(123))
    start = () -> fresh(T, [(0, 1, 0), (0, 2, 0)], deepcopy(gas))
    st, ps = start()
    step!(st, ps, one(T))
    record = H._checkpoint_state(st, ps)
    @assert record.last_elastic != H._zero_ionizing_es_elastic_exchange()
    corrupt =
        merge(record, (source_policy = :elastic_exact_subnormal_depth_then_ionization_post_drift,))
    # No positive represented speed has zero rounded probability at nσ*dt=64, even the very smallest one.
    old_first = -expm1(-T(64) * nextfloat(zero(T)))
    @assert old_first > 0
    dest, dps = start()
    status = try
        H._restore_checkpoint_state!(dest, dps, corrupt)
        :accepted
    catch err
        err isa ArgumentError || rethrow()
        :rejected
    end
    println(
        "modified policy type=$T mode=$mode expected=rejected actual=$status step=$(dest.step) old_first=$old_first",
    )
end
for T in (Float32, Float64)
    for seed in ((T == Float32 ? 17 : 1), 2)
        verify_cancellation(T, seed)
    end
    zero_draw(T)
    zero_draw(T; split = true)
    damaged(T)
    damaged(T; mode = :recoiling)
end
