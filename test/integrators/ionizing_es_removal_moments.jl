using HybridPlasmaPIC, Random, Test
const HP = HybridPlasmaPIC

# Independent per-event rational oracle. Form each neutral velocity before
# accumulating its kinetic energy, including the cross term between parents.
function direct_moments(events, weights, masses)
    Q = Rational{BigInt}
    me, mi = map(Q, masses)
    mt = me + mi
    energy = product = neutral = Q(0)
    momentum = zeros(Q, 3)
    for (event, weight) in zip(events, weights)
        w = Q(weight)
        neutral += w
        for j = 1:3
            e = Q(event.electron_velocity[j])
            i = Q(event.ion_velocity[j])
            v = (me * e + mi * i) / mt
            momentum[j] += mt * w * v
            energy += w * (me * e^2 + mi * i^2) / 2
            product += w * mt * v^2 / 2
        end
    end
    return (; neutral, energy, neutral_energy = product, momentum = Tuple(momentum))
end

function check_moments(T, partial)
    species = [ParticleSet{1,T}(0; q = sign, m = 1) for sign in (-1, 1)]
    config =
        partial ? (; rate = 1, policy = :unequal_weight, rng = Xoshiro(43)) :
        (; rate = 1, weight = T(1.25), rng = Xoshiro(43))
    rec = HP._ionizing_es_recombination_setup(T, config, species)
    rng = Xoshiro(5811)
    weights = T[]
    hi, lo = floatmax(T), nextfloat(zero(T))
    for j = 1:1025
        ids = (UInt64(2j - 1), UInt64(2j))
        w = partial ? (j == 2 ? hi : j == 3 ? lo : rand(rng, T)) : rec.weight
        e =
            j == 1 ? (lo, -lo, zero(T)) :
            j == 2 ? (hi, -hi, one(T)) : j == 3 ? (one(T), hi, lo) : ntuple(_ -> randn(rng, T), 3)
        i = j <= 3 || iseven(j) ? map(-, e) : ntuple(_ -> randn(rng, T), 3)
        event = (; ids, electron_velocity = e, ion_velocity = i)
        if partial
            event = (;
                step = j,
                ids,
                before = (w, w),
                debit = w,
                after = (zero(T), zero(T)),
                electron_velocity = e,
                ion_velocity = i,
            )
        end
        push!(rec.events, event)
        push!(weights, w)
    end

    for masses in ((T(1), T(1)), (T(1.3), T(4.7)), (lo, hi))
        st = (; factors = ((-one(T), masses[1]), (one(T), masses[2])))
        for n in (0, 1, 15, 16, 17, 1025)
            events = view(rec.events, 1:n)
            expected = direct_moments(events, weights, masses)
            @test HP._ionizing_es_removal_moments(st, events, rec) == expected
            @test HP._ionizing_es_removal_moments(st, reverse(events), rec) == expected
        end
        for bad in (T(NaN), T(Inf), T(-Inf))
            events = rec.events[1:16]
            events[end] = (; events[end]..., electron_velocity = (bad, zero(T), zero(T)))
            @test_throws ArgumentError HP._ionizing_es_removal_moments(st, events, rec)
        end
    end
end

@testset "Recombination moments at $T with partial removal $partial" for T in (Float32, Float64),
    partial in (false, true)

    check_moments(T, partial)
end
