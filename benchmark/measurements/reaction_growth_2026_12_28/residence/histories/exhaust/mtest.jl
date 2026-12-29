using HybridPlasmaPIC, Random, Test, Serialization, FFTW
FFTW.set_num_threads(1)
@assert startswith(pathof(HybridPlasmaPIC), pwd())
@show VERSION pathof(HybridPlasmaPIC)
include(joinpath(pwd(), "test", "support", "TestSupport.jl"))
using .TestSupport
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const old = ARGS[1] == "old"
const TMP = ARGS[2]
mkpath(TMP)
function gas(T, kind; profile = false, steps = 3)
    g = FourierGrid((4,), (one(T),))
    e, i = ps = [ParticleSet{1,T}(1; q, m = q < 0 ? 1 : 4) for q in (-1, 1)]
    i.id[1] = 2
    e.x[1][1] = i.x[1][1] = T(1 // 8)
    U = kind === :rest ? zero(T) : kind === :fast ? T(2)^24 : T(1 // 4)
    wind = (zero(T), U, zero(T))
    feed = kind in (:fed, :feedonly, :profile)
    initial = kind === :feedonly ? 0 : 8
    pulse = (times = (0, 1), rates = (1, 1))
    supply = kind === :profile ? (times = (0, 1), rates = (4, 12)) : 8
    inlet = feed ? (rate = supply, velocity = wind, thermal_energy_per_neutral = 1 // 2) : nothing
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = initial,
        neutral_velocity = wind,
        neutral_thermal_energy = initial // 2,
        neutral_exhaust = pulse,
        neutral_feed = inlet,
        cross_section = 0,
        E_iz = 0,
        rng = Xoshiro(3),
    )
    init!(st, ps)
    for k = 1:steps
        step!(st, ps, 1)
    end
    return st, ps
end
function heat(row)
    return row.energy - sum(abs2, row.momentum) / (2row.mass)
end
function run(T, kind)
    src = gas(T, kind)
    stock = src[1].thermal_bath
    good = stock.total_exhaust
    @test good.mass == (kind in (:fed, :profile) ? 40 : 20)
    @test heat(good) == good.mass / 10
    @test iszero(stock.last_exhaust.mass)
    for mode in (:raw, :archive)
        dump =
            mode === :raw ? save_checkpoint : (file, r...) -> archive_run(file, r...; rng_seed = 3)
        fetch = mode === :raw ? load_checkpoint! : load_archive!
        dst = gas(T, kind; steps = 1)
        fname = joinpath(TMP, "$(T)_$(kind)_$(mode)")
        dump(fname, src...)
        fetch(dst..., fname)
        @test isempty(
            differences(
                contents(H._checkpoint_state(dst...)),
                contents(H._checkpoint_state(src...)),
            ),
        )
        previous = read(fname)
        snap = contents(H._checkpoint_state(dst...))
        for delta in (-Q(1), Q(1), Q(1 // big(2)^110), -heat(good))
            row = merge(good, (energy = good.energy + delta,))
            stock.total_exhaust = row
            @test heat(row) >= 0
            @test heat(row) != row.mass / 10
            wrong = string(fname, "_", numerator(delta), "_", denominator(delta))
            if old
                dump(wrong, src...)
                fetch(dst..., wrong)
                @test heat(dst[1].thermal_bath.total_exhaust) == heat(row)
                @test !isempty(differences(contents(H._checkpoint_state(dst...)), snap))
            else
                @test_throws "exhaust energy" dump(fname, src...)
                @test read(fname) == previous
                @test_throws "exhaust energy" fetch(dst..., wrong)
                @test isempty(differences(contents(H._checkpoint_state(dst...)), snap))
                @test !dst[1].busy[] && !src[1].busy[]
            end
            stock.total_exhaust = good
        end
        if !old
            step!(dst..., 1 // 8)
            control = gas(T, kind)
            step!(control..., 1 // 8)
            @test isempty(
                differences(
                    contents(H._checkpoint_state(dst...)),
                    contents(H._checkpoint_state(control...)),
                ),
            )
        end
    end
    println(
        "verified mode=",
        kind,
        " T=",
        T,
        " earlier_mass=",
        good.mass,
        " earlier_heat=",
        heat(good),
    )
    flush(stdout)
end
@testset "Conservative Maxwellian residence" begin
    for T in (Float64, Float32), kind in (:rest, :wind, :fast, :fed, :feedonly, :profile)
        run(T, kind)
    end
end

function stress(T, mode, seed)
    g = FourierGrid((8,), (one(T),))
    rng = Xoshiro(seed)
    n = 12
    e, i = ps = [ParticleSet{1,T}(n; q = sign * 2^-30, m = sign < 0 ? 1 : 4) for sign in (-1, 1)]
    i.id .+= n
    e.weight .= i.weight .= T.(1:n) ./ T(128)
    e.x[1] .= i.x[1] .= rand(rng, T, n)
    e.v[2] .= rand(rng, T, n) .+ T(0.9)
    U = mode === :fast ? T(2)^24 : T(1 // 4)
    wind = (T(0), U, T(0))
    inlet = (rate = 3, velocity = (T(1 // 2), U, T(1 // 8)), thermal_energy_per_neutral = 3 // 16)
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = 64,
        neutral_velocity = wind,
        neutral_thermal_energy = 5,
        neutral_exhaust = mode === :decay ? T(1 // 16) : T(1 // 8),
        neutral_feed = mode === :decay ? nothing : inlet,
        cross_section = mode === :fast ? T(0) : T(1 // 32),
        E_iz = T(1 // 8),
        rng = Xoshiro(seed + 42),
    )
    init!(st, ps)
    for k = 1:12
        step!(st, ps, T(rand(rng, 1:8)) / T(128))
        if k in (3, 4, 7, 12)
            record = H._checkpoint_state(st, ps)
            H._restore_checkpoint_state!(st, ps, record)
            @test isempty(differences(contents(H._checkpoint_state(st, ps)), contents(record)))
        end
    end
    st.total.events
end
@testset "Mixed feed, reaction, decay, common fast drift" begin
    for T in (Float32, Float64), mode in (:decay, :mixed, :fast)
        counts = sum(stress(T, mode, j) for j = 1:5)
        @test (mode === :fast ? counts == 0 : counts > 0)
        println("stress ", (T, mode, counts))
    end
end
