using HybridPlasmaPIC, Test, Random
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
function rate_controls(::Type{T}, moments, law) where {T}
    weights = T[0, 1/4, 5/4, 2]
    velocity = (one(T), zero(T), zero(T))
    cold = [(; inventory = w, velocity) for w in weights]
    cfg =
        moments ?
        (;
            neutral_cell_baths = [(; r..., thermal_energy = zero(T)) for r in cold],
            neutral_cell_bath_transport = :ballistic_moments,
        ) : (; neutral_cells = cold, neutral_cell_transport = :ballistic_periodic)
    g = FourierGrid((4,), (one(T),))
    species = map([(-1, 1), (1, 4)]) do (q, m)
        p = ParticleSet{1,T}(1; q, m)
        p.id[1] = q < 0 ? 1 : 2
        p.weight[1] = T(1 / 32)
        p
    end
    threshold = T(1 / 8)
    area =
        law == :constant ? T(3 / 8) :
        (energy = (T(1 / 4), T(3 / 4)), cross_section = (T(1 / 4), T(1 / 2)), above_table = law)
    st = IonizingElectrostaticPIC(
        g,
        species;
        E_iz = threshold,
        cross_section = area,
        rng = Xoshiro(17),
        cfg...,
    )
    init!(st, species)
    xs = T[0, prevfloat(T(1 / 4)), 1/4, nextfloat(T(1 / 4)), 1/2, 3/4, prevfloat(one(T))]
    batch =
        moments ?
        H._ionizing_es_cell_maxwell_batch(st, st.thermal_bath, st.thermal_bath.remaining, (xs,)) :
        H._ionizing_es_cell_batch(st, st.neutral_streams, (xs,), Q.(weights))
    chosen = moments ? batch.cells : batch.targets
    count = drawn = hit = unrounded_difference = 0
    max_gap = 0
    for k in eachindex(xs),
        incoming in T[1, 1/2, prevfloat(T(1 / 2)), nextfloat(T(1 / 2)), 1/4, 0, -1],
        seed = 1:10

        rel = abs(Q(incoming) - 1)
        e = rel^2 / 2
        j = floor(Int, Q(xs[k]) * 4) + 1
        factor = if law == :constant
            Q(3 / 8)
        elseif e < Q(1 / 4)
            Q(0)
        elseif e > Q(3 / 4)
            law == :zero ? Q(0) : Q(1 / 2)
        else
            Q(1 / 4) + (e - Q(1 / 4)) / 2
        end
        rate = e > Q(threshold) ? 4Q(weights[j]) * rel * factor : Q(0)
        # The target-selection policy rounds the positive square root to T.
        # The only midpoint here is 1 - prevfloat(1/2), rounding to even.
        speed = incoming == prevfloat(T(1 / 2)) ? Q(1 / 2) : rel
        @test speed == Q(T(rel))
        represented_rate = e > Q(threshold) ? 4Q(weights[j]) * speed * factor : Q(0)
        u = rand(Xoshiro(seed), T)
        anchor = iszero(rate) ? T(1) : T(-log1p(-u) / Float64(rate))
        for dt in (prevfloat(anchor), anchor, nextfloat(anchor), T(1 / 8), T(16))
            a = Xoshiro(seed)
            b = copy(a)
            exact_speed_p = -expm1(-T(rate * Q(dt)))
            p = -expm1(-T(represented_rate * Q(dt)))
            no_round = exact_speed_p > zero(T) && rand(copy(a), T) < exact_speed_p
            yes = p > zero(T) && rand(a, T) < p
            actual = H._ionization_select_target!(
                batch,
                (incoming, zero(T), zero(T)),
                one(T),
                threshold,
                zero(T),
                dt,
                b,
                k,
            )
            @test actual == yes
            @test a == b
            actual && @test last(chosen) == j
            if no_round != actual
                @test law == :constant && incoming == prevfloat(T(1 / 2))
                @test exact_speed_p > p && no_round
                U = T == Float64 ? UInt64 : UInt32
                gap = Int(reinterpret(U, exact_speed_p) - reinterpret(U, p))
                max_gap = max(max_gap, gap)
                unrounded_difference += 1
            end
            hit += yes
            drawn += !iszero(p)
            count += 1
        end
    end
    @test hit == length(chosen)
    println("RATE ", (; T, moments, law, count, drawn, hit, unrounded_difference, max_gap))
    flush(stdout)
end
@testset "Cold gas rates by exact cell membership and energy" begin
    for T in (Float32, Float64), moments in (false, true), law in (:constant, :hold, :zero)
        rate_controls(T, moments, law)
    end
end
