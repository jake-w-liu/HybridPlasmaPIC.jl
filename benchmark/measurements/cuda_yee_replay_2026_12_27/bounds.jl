using HybridPlasmaPIC, Random, Test
const _CH = HybridPlasmaPIC
include("../../../ext/cuda_yee_em/charge_replay.jl")
function coverage()
    seed = MersenneTwister(0x8997)
    scratch = BigInt(0)
    hit = 0
    for trial = 1:2400
        n = trial % 8 + 2
        q = iseven(trial ÷ 2) ? 1 : -1
        h = rand(seed, -1022:1023)
        a = [q * ldexp(1 + rand(seed), clamp(h + rand(seed, -4:4), -1022, 1023)) for k = 1:n]
        if trial % 3 == 0
            a[1] = q * floatmin()
            a[2] = q * floatmax()
        elseif trial % 3 == 1
            a[1] = q * floatmax()
            a[2] = q * ldexp(1.0, 971)
        end
        t = _CH._DyadicSum()
        for x in a
            _cye_charge_term!(t, scratch, x)
        end
        @assert _CH._exact_rational(t) == sum(Rational{BigInt}, a)
        x =
            trial % 7 == 0 ? 0.0 :
            trial % 3 == 0 ? -a[2] : trial % 3 == 1 ? -a[1] : -q * maximum(abs, a)
        y = iszero(x) ? x : x / 2
        start, stop = minmax(x, y)
        lo, hi = _cye_charge_bounds(start, stop, n, t)
        for k = 1:32
            shuffle!(seed, a)
            v = k % 2 == 0 ? x : y
            for d in a
                v += d
            end
            isfinite(v) || continue
            @assert lo <= v <= hi
            hit += 1
        end
    end
    println((; checked = 2400, orders = hit))
end
coverage()
