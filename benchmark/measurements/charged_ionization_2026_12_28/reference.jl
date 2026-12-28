# No PIC dependency. All amplitudes are normalized by the incident electron wave.
function cic_response(nodes)
    return sinc(1 / nodes)^2, sinc(2 / nodes)
end

function continuous(T; nodes = Inf, steps_per_unit = 4096)
    S, R = cic_response(nodes)
    function rate(t, y)
        F, Q, U, C = y
        b = t / (1 + t)
        d = (1 / (1 + t))^2
        return (Q, -1.25 * (1 + b) * R * F - 0.5d * U, -R * F, -b * R * F)
    end
    h = 1 / steps_per_unit
    y = (0.0, S, S, 0.0)
    for j = 1:round(Int, T / h)
        t = (j - 1) * h
        a = rate(t, y)
        b = rate(t + h / 2, y .+ (h / 2) .* a)
        c = rate(t + h / 2, y .+ (h / 2) .* b)
        d = rate(t + h, y .+ h .* c)
        y = y .+ (h / 6) .* (a .+ 2 .* b .+ 2 .* c .+ d)
    end
    F, Q, U, C = y
    # At finite M use only F. At M = infinity all moments are physical.
    return (; F, Q, U, C, b = T / (1 + T), W = F^2)
end

function split_wave(T, h; nodes = Inf, wrong = :none)
    S, R = cic_response(nodes)
    a = wrong === :reverse ? -1.25 : 1.25
    r = wrong === :uncorrected ? 1.0 : 0.5
    prime = wrong === :fullkick ? 1.0 : 0.5
    F, b, C, variance = 0.0, 0.0, 0.0, 0.0
    q, u, Q, U = S, S, 1.0, 1.0
    for _ = 1:round(Int, T / h)
        F += h * q
        p = -expm1(-h * (1 - b))
        d = (1 - b) * p
        variance = ((1 - p) * (1 - h * (1 - b)))^2 * variance + d * (1 - p)
        parents = wrong === :suppress ? 1.0 : 1 + b + prime * d
        q -= (1 - r) * d * u + a * h * parents * R * F
        Q -= (1 - r) * d * U + a * h * parents * S * F
        s = wrong === :reverse ? -1.0 : 1.0
        u -= s * h * R * F
        U -= s * h * S * F
        C -= s * h * (b + prime * d) * S * F
        b += d
    end
    Q += 0.5 * a * h * (1 + b) * S * F
    C += 0.5 * h * b * S * F
    return (; F, Q, C, b, variance)
end
