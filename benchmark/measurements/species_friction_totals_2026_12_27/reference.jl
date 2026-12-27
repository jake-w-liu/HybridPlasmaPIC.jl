# Compare the mixed moments and force with exact sums of the same deposits.
using HybridPlasmaPIC, Random
const H = HybridPlasmaPIC
Q(x) = Rational{BigInt}(x)

function probe(T, m)
    rng = Xoshiro(10263 + m)
    N = 96
    vec() = ntuple(_ -> zeros(T, N), 3)
    w = H._SpeciesFriction{1,T}((N,); recoil = [vec() for _ = 1:m])
    qs = [(q = T(i), m = T(i^2)) for i = 1:m]
    H._set_friction_species!(w, qs)
    n = zeros(T, N)
    for i = 1:N, s = 1:m
        # All ratios are exactly 7/25, 3/4 and -1/2 before a perturbation.
        a = T(rand(rng, 1:128)) * T(2)^rand(rng, -60:0)
        d = 100a
        n[i] += d
        w.density[s][i] = d
        w.flux[s][1][i] = 28a
        w.flux[s][2][i] = 75a
        w.flux[s][3][i] = -50a
        if s == 1 && iseven(i)
            w.flux[s][mod1(i, 3)][i] = nextfloat(w.flux[s][mod1(i, 3)][i])
        end
    end
    H._mix_friction!(w, one(T))
    H._carry_friction!(w, vec(), vec(), n, one(T))
    worst = 0.0
    for i = 1:N
        d = [Q(x[i]) for x in w.density]
        ratio = Q.(w.ratio)
        P = sum(ratio .* d)
        S = 0 // BigInt(1)
        for c = 1:3
            f = [Q(ff[c][i]) for ff in w.flux]
            slip = sum(d) .* f ./ d .- sum(f)
            G = sum(d .* ratio .* slip) / P
            S += sum(d .* ratio .* slip .^ 2) / P
            part = sum(d) .* ratio ./ P
            R = part .* slip
            for (computed, expected) in zip([w.field[c][i]; [r[c][i] for r in w.recoil]], [G; R])
                if iszero(expected)
                    @assert iszero(computed) (T, m, i, c, computed, expected)
                elseif abs(T(expected)) >= floatmin(T)
                    worst = max(worst, Float64(abs(Q(computed) / expected - 1)))
                end
            end
        end
        if iszero(S)
            @assert iszero(w.heat[i])
        elseif T(S) >= floatmin(T)
            worst = max(worst, Float64(abs(Q(w.heat[i]) / S - 1)))
        end
    end
    println((; T, m, N, worst, relative_eps = worst / eps(T)))
    @assert worst < 32eps(T)
end

for T in (Float32, Float64), m in (2, 3, 6, 12)
    probe(T, m)
end
