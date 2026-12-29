using HybridPlasmaPIC, Test, Random
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
function brute!(visits, grid, pos, frame, widths, duration)
    clocks = Set{Rational{Int}}()
    for d in eachindex(grid)
        grid[d] == 1 && continue
        u = frame[d] * duration
        iszero(u) && continue
        exactpos = pos[d] / widths[d]
        shift = u / widths[d]
        lastpos = exactpos + length(visits) * shift
        for k = ceil(Int, min(exactpos, lastpos)):floor(Int, max(exactpos, lastpos))
            time = (k - exactpos) / shift
            isinteger(time) && continue
            push!(clocks, time)
        end
    end
    for t in clocks
        visits[floor(Int, t)+1] += 1
    end
end
function invariants(seed, tries)
    rng = Xoshiro(seed)
    total, rare, rich, zero = 0, 0, 0, 0
    for i = 1:tries
        i % 1000 == 0 && (println("donor trial ", i); flush(stdout))
        D = rand(rng, 1:3)
        grid = ntuple(_ -> rand(rng, 1:4), D)
        widths = ntuple(_ -> rand(rng, 1:7) // rand(rng, 1:7), D)
        duration = rand(rng, 1:8) // rand(rng, 1:8)
        n = rand(rng, 1:105)
        visits = zeros(Int, n)
        windows = H._IonizingESResidenceWindow[]
        base = 0
        donors = rand(rng, 1:4)
        for j = 1:donors
            pos = ntuple(d -> rand(rng, 0:19) // rand(rng, 1:19), D)
            frame = ntuple(d -> rand(rng, -19:19) // rand(rng, 1:19), D)
            if rand(rng) < 0.25
                pos = ntuple(d -> (1 // 2) * widths[d], D)
                frame = ntuple(d -> rand(rng, -2:2) * widths[d] / duration * (3 // 5), D)
            end
            brute!(visits, grid, pos, frame, widths, duration)
            base += H._ionizing_es_residence_crossings!(
                windows,
                grid,
                Q.(pos),
                Q.(frame),
                Q.(widths),
                Q(duration),
                n,
            )
        end
        peak = maximum(visits)
        rare += argmax(visits) > 32
        zero += iszero(peak)
        rich += length(windows) > 3
        for k = 0:n-1
            actual = base + sum(w -> H._ionizing_es_residence_contains(w, k), windows; init = 0)
            visits[k+1] == actual || error((; i, k, windows, base, n, visits, actual))
        end
        for limit in (peak - 1, peak, peak + 1)
            exceeds = H._ionizing_es_residence_excess(windows, n, limit - base)
            (peak > limit) == exceeds || error((; i, windows, base, n, visits, limit, exceeds))
        end
        total += n
    end
    @show tries total rare rich zero
end
function arbitrary(seed, tries)
    rng = Xoshiro(seed)
    for i = 1:tries
        n = rand(rng, 1:200)
        windows = H._IonizingESResidenceWindow[]
        for _ = 1:rand(rng, 1:5)
            q = rand(rng, 2:250)
            a = rand(rng, 1:q-1)
            l = rand(rng, 0:q-1)
            width = rand(rng, 1:q-1)
            push!(windows, (a, q, l, l + width - 1, 1))
        end
        brute = any(k -> all(w -> mod(w.a * k - w.lo, w.q) <= w.hi - w.lo, windows), 0:n-1)
        search = H._ionizing_es_residence_overlap(windows, n, Ref(typemax(Int)))
        search == brute || error((; windows, n, search, brute))
    end
    @show tries
end
@time arbitrary(0xab13, 12000)
@time invariants(0xcafe, 10000)
