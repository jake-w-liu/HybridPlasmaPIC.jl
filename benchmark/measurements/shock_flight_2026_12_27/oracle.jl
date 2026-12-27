# Unit-box tests in test/initial_conditions/reflecting_wall_shock.jl
# exercise the public steps. Here vary the units and move the post-kick
# speed by one representable value on either side of each face.
using HybridPlasmaPIC, Random

const HP = HybridPlasmaPIC
const Q = Rational{BigInt}

function check(T)
    rng = Xoshiro(47)
    reflected = lost = flights = landings = rejected = 0
    low, high = exponent(floatmin(T)), exponent(floatmax(T))
    for sample = 1:4096
        L = ldexp(one(T), rand(rng, low:high-2))
        dt = ldexp(one(T) + rand(rng, T), rand(rng, low+1:high-1))
        x = rand(rng, (zero(T), rand(rng, T) * L, prevfloat(L), L))
        face = rand(rng, (-L, zero(T), L))
        fraction = sample % 2 == 0 ? one(T) : rand(rng, T)
        fraction == 0 && continue
        speed = T((Q(face) - Q(x)) / (Q(dt) * Q(fraction)))
        for v in (prevfloat(speed), speed, nextfloat(speed))
            isfinite(v) || continue
            raw = x + v * dt * fraction
            y = isfinite(raw) ? raw : HP._inlet_position(x, v, dt, fraction)
            path = HP._shock_flight(x, v, dt, L, y, fraction)
            position = Q(x) + Q(v) * Q(dt) * Q(fraction)
            @assert path.turn == (position < 0)
            @assert path.lost == (abs(position) > Q(L))
            flights += 1
            reflected += path.turn
            lost += path.lost
            budget = 16Q(eps(T)) * Q(L) + 8Q(nextfloat(zero(T)))
            if abs(position) > 2Q(L)
                # One quantum of a subnormal speed can carry the particle
                # many box lengths. The exact path must round once here.
                @assert path.position == T(position)
            else
                @assert abs(Q(path.position) - position) <= budget
            end
            fraction == one(T) && (path.turn || path.lost) || continue
            remaining = Q(dt) - ((v < 0 ? 0 : Q(L)) - Q(x)) / Q(v)
            @assert remaining > 0
            incoming = T(rand(rng, (1 // 4, 1 // 2, 1, 9 // 8, 2)) * Q(L) / remaining)
            isfinite(incoming) && incoming > 0 || continue
            distance = Q(incoming) * remaining
            upstream = rand(rng, Bool)
            if distance > Q(L)
                try
                    HP._leroy_drift_position(path.position, v, incoming, L, dt, upstream, x)
                    error("accepted a second crossing")
                catch err
                    @assert err isa DomainError && occursin("crosses the box again", err.msg)
                end
                rejected += 1
            else
                actual = HP._leroy_drift_position(path.position, v, incoming, L, dt, upstream, x)
                expected = upstream ? Q(L) - distance : distance
                @assert 0 <= actual <= L && abs(Q(actual) - expected) <= budget
                landings += 1
            end
        end
    end
    println((; T, flights, reflected, lost, landings, rejected))
end

println((; VERSION, threads = Threads.nthreads()))
for T in (Float32, Float64)
    check(T)
end
