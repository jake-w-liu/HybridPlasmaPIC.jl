using LinearAlgebra
const INITIAL = [1.0, 0.0, 0.5, 1.0, 0.0, 0.0, 1 / 3, 2 / 3, 0.0, 0.0]
const NUMBERS = (2, 6, 7, 1, 4)
const NAMES = (:Ey, :E2, :Tyy_minus_T3, :Dy, :D2)
const MODES = ((1.0, 1.0), (1.5, 0.5))
const TIMES = 1:4

# D, E and trace (T,M,C,K) and y anisotropy (t,m,c,k).
function generators(N)
    field = zeros(10, 10)
    field[1, 2] = 2
    field[2, 1] = -1
    sub = [0.0 0 2 0; 0 0 4 0; 0 -1 0 2; 0 0 -2 0]
    field[3:6, 3:6] = sub
    field[7:10, 7:10] = sub
    src = zeros(10, 10)
    src[1, 1] = -1
    src[4, 3] = 2 / N
    src[4, 4] = -2 + 1 / N
    src[5, 5] = -1
    src[7, 7] = -1.5
    src[7, 8] = -0.75
    src[8, 7] = -1 / N
    src[8, 8] = -2 - 0.5 / N
    src[9, 9] = -1
    return src, field
end
function continuous(N)
    S, F = generators(N)
    # Both derivatives act in physical time.
    @assert norm(S * F - F * S) > 1
    reference = hcat([exp(t * (S + F)) * INITIAL for t in TIMES]...)
    @assert maximum(abs, reference[3, :] + reference[6, :] .- 0.5) < 2e-14
    if N == 1
        # Direct relative-particle SDE for a single pair. The trace of M
        # has no diffusive drift, and its traceless component loses 3M.
        for (chunk, lambda) in ((4:6, 0.0), (8:10, 3.0))
            D = [-lambda 4.0 0.0; -1.0 -1.0 2.0; 0.0 -2.0 0.0]
            for (i, t) in enumerate(TIMES)
                @assert norm(exp(t * D) * INITIAL[chunk] - reference[chunk, i]) < 1e-14
                @assert abs(reference[first(chunk), i] - 2reference[first(chunk)-1, i]) < 1e-14
            end
        end
    end
    return reference[[NUMBERS...], :]
end

function scatter!(x, N, h)
    c = exp(-h)
    t = tanh(h / 2)
    q = (1 - t) * (1 - 2t) / ((1 + t) * (1 + 2t))
    x[1] *= c
    x[4] = c^2 * x[4] + (1 - c^2) * (x[3] + x[4] / 2) / N
    x[5] *= c
    G = x[7] + x[8] / 2
    x[7] += (q - 1) * G / 2
    x[8] = c^2 * x[8] + (q - c^2) * G / N
    x[9] *= c
    return x
end
function kick!(x, h)
    x[1] += 2h * x[2]
    for j in (3, 7)
        _, _, C, K = x[j:j+3]
        x[j] += 2h * (C + h * K)
        x[j+1] += 4h * (C + h * K)
        x[j+2] += 2h * K
    end
end
function drift!(x, h)
    x[2] -= h * x[1]
    for j in (3, 7)
        _, M, C, _ = x[j:j+3]
        x[j+3] += -2h * C + h^2 * M
        x[j+2] -= h * M
    end
end
function discrete(N, h, pattern; opening = true, closing = true)
    x = copy(INITIAL)
    history = zeros(5, length(TIMES))
    count = Int(1 / h)
    @assert iseven(count)
    for i in TIMES
        for j = 1:count
            step = h * pattern[mod1(j, 2)]
            opening && scatter!(x, N, step / 2)
            kick!(x, step / 2)
            drift!(x, step)
            kick!(x, step / 2)
            closing && scatter!(x, N, step / 2)
            @assert N != 1 || (abs(x[4] - 2x[3]) < 2e-13 && abs(x[8] - 2x[7]) < 2e-13)
        end
        history[:, i] = x[[NUMBERS...]]
    end
    return history
end

function oracle()
    for N in (1, 1024), pattern in MODES
        target = continuous(N)
        errs = map((1 / 32, 1 / 64, 1 / 128)) do h
            result = discrete(N, h, pattern)
            [norm(result[k, :] - target[k, :]) / norm(target[k, :]) for k = 1:3]
        end
        for k = 1:3
            p = [log2(errs[j][k] / errs[j+1][k]) for j = 1:2]
            desired = k == 3 && N > 1 ? 1 : 2
            limit = desired == 1 ? 0.35 : 0.3
            println((;
                N,
                pattern,
                observable = NAMES[k],
                errors = [v[k] for v in errs],
                p,
                desired,
                pass = maximum(abs, p .- desired) < limit,
            ))
        end
    end
    for pattern in MODES
        expected = discrete(1024, 0.25, pattern)
        for bad in (:no_opening, :no_closing, :one_partner)
            result = discrete(
                bad == :one_partner ? 1 : 1024,
                0.25,
                pattern;
                opening = bad != :no_opening,
                closing = bad != :no_closing,
            )
            gap = maximum(abs, result[1:3, :] - expected[1:3, :])
            println((; pattern, bad, gap))
            @assert gap > 1e-3
        end
    end
    flush(stdout)
end
