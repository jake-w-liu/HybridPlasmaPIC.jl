# Conditional wave-free force on a fixed 3V sample. Does not advance the box,
# draw scattering angles, or use the particle solver's random stream.
using Statistics: mean, std

const FORCE_H = (0.005, 0.0025, 0.00125)
const FORCE_INTERVAL = (160.1125, 160.155)

# SplitMix64, Steele/Lea/Flood (2014). Portable ion quadrature only: each
# uniform word is mapped without modulo bias by rejecting its low remainder.
mutable struct IonDraws
    state::UInt64
    count::UInt64
    threshold::UInt64
    function IonDraws(seed, n)
        n > 0 || throw(ArgumentError("empty ion sample"))
        u = UInt64(n)
        return new(UInt64(seed), u, -u % u)
    end
end
@inline function ion_index!(d::IonDraws)
    while true
        z = d.state += 0x9e3779b97f4a7c15
        z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
        z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
        z = z ⊻ (z >> 31)
        z >= d.threshold && return 1 + Int(z % d.count)
    end
end

function field_expectations(e, i, nref, m, escape, ae, ai, reps, seed)
    ne_count, ni_count = size(e, 2), size(i, 2)
    size(e, 1) == size(i, 1) == 3 &&
        2 <= ne_count <= ni_count &&
        m > 0 &&
        nref > 0 &&
        escape >= 0 &&
        reps >= 2 &&
        all(isfinite, e) &&
        all(isfinite, i) &&
        all(isfinite, (m, escape, ae, ai)) ||
        throw(ArgumentError("invalid conditional force inputs"))
    ne, ni = ne_count / nref, ni_count / nref
    response = ne + ni / m
    # Each ep pair changes e by m/(m+1) times the relative increment;
    # momentum conservation multiplies its current contribution by (1+1/m).
    # Their product is one, including for the unpaired excess ion markers.
    weight = ne / response
    strength = ni * (1 + inv(m))^2
    draws = IonDraws(seed, ni_count)
    per_marker = zeros(3, ne_count)
    pairing = zeros(3, reps)
    for r = 1:reps
        @inbounds for j = 1:ne_count
            k = ion_index!(draws)
            x, y, z = e[1, j] - i[1, k], e[2, j] - i[2, k], e[3, j] - i[3, k]
            g2 = x * x + y * y + z * z
            iszero(g2) && continue
            rate = strength / (sqrt(g2) * g2)
            for l in eachindex(FORCE_H)
                h = FORCE_H[l]
                f = weight * z * expm1(-h * rate) / h # spherical heat dipole E[cos χ]=exp(-s)
                pairing[l, r] += f
                per_marker[l, j] += f
            end
        end
    end
    pairing ./= ne_count
    per_marker ./= reps
    coll = vec(mean(pairing; dims = 2))
    loss = [
        iszero(escape) ? 0.0 :
        weight * mean(vz -> expm1(-h * abs(vz) / (3escape)) * vz, view(e, 3, :)) / h for
        h in FORCE_H
    ]
    bath = (ne * ae - ni * ai) / response
    return Dict(
        "ne" => ne,
        "ni" => ni,
        "response" => response,
        "ue" => mean(view(e, 3, :)),
        "ui" => mean(view(i, 3, :)),
        "E_collision" => coll,
        "E_escape" => loss,
        "E_bath" => bath,
        "E_total" => coll .+ loss .+ bath,
        "ion_pair_se" => vec(std(pairing; dims = 2)) ./ sqrt(reps),
        "electron_marker_se" => vec(std(per_marker; dims = 2)) ./ sqrt(ne_count),
    )
end

# Both interpolants are piecewise linear. Integrate their product exactly over
# the union of knots, including the pulse fall. No subwindow or extrapolation.
function conditional_work(rows, clock, current, interval)
    t = Float64[r["t"] for r in rows]
    lo, hi = interval
    all(diff(t) .> 0) &&
        first(t) <= lo < hi <= last(t) &&
        all(diff(clock) .> 0) &&
        first(clock) <= lo < hi <= last(clock) &&
        length(clock) == length(current) ||
        throw(ArgumentError("force and current must bracket the interval"))
    grid = sort!(unique!([lo; hi; filter(x -> lo < x < hi, t); filter(x -> lo < x < hi, clock)]))
    function interp(x, y, q)
        k = min(searchsortedlast(x, q), length(x) - 1)
        a = (q - x[k]) / (x[k+1] - x[k])
        return (1 - a) * y[k] + a * y[k+1]
    end
    b = [interp(clock, current, q) for q in grid]
    function integrate(f)
        v = [interp(t, f, q) for q in grid]
        return sum(
            (grid[j+1] - grid[j]) * ((2b[j] + b[j+1]) * v[j] + (b[j] + 2b[j+1]) * v[j+1]) / 6 for
            j = 1:length(grid)-1
        )
    end
    return map(eachindex(FORCE_H)) do j
        c = integrate([r["E_collision"][j] for r in rows])
        s = integrate([r["E_escape"][j] for r in rows])
        a = integrate([r["E_bath"] for r in rows])
        endpoint = interp(t, [r["E_total"][j] for r in rows], hi)
        Dict(
            "h" => FORCE_H[j],
            "collision" => c,
            "escape" => s,
            "bath" => a,
            "total" => c + s + a,
            "endpoint_field" => endpoint,
        )
    end
end
