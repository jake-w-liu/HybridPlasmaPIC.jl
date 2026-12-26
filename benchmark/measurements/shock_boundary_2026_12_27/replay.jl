# Independent Mach 10 intervention. See contract.md.
module ArrivalReplay
using Random
include(joinpath(@__DIR__, "..", "shock_reductions_2026_12_27", "gradient.jl"))
const G = GradientExperiment
const H = G.H
const DT = 0.005
const OFFSET = 30 * 1e-6
const Velocity = NTuple{3,Float64}

# Generate the exact length-30 load once. Extend a copy on the downstream
# side using a disjoint stream and equal weights.
function initial(seed)
    jump = H.rankine_hugoniot(H.MHDState(1.0, 10.0, 0.0, 1.0, 0.0, 1.0), 5 / 3)
    X = jump.X
    @assert abs(X - 1600 / (215 + sqrt(215^2 + 3200))) < 1e-13
    w = (22X + 8) / 20_000
    ps = H.ParticleSet{1,Float64}(20_000)
    ps.weight .= w
    rng = MersenneTwister(seed)
    share(x) = clamp(22.5 - x, 0.0, 1.0)
    density(x) = 1 + (X - 1) * share(x)
    for i in eachindex(ps.weight)
        x = 30 * rand(rng)
        while X * rand(rng) > density(x)
            x = 30 * rand(rng)
        end
        heat = sqrt(0.5 + (X / 2 - 0.5) * share(x))
        ps.x[1][i] = x
        ps.v[1][i] = -10 / density(x) + heat * randn(rng)
        ps.v[2][i], ps.v[3][i] = heat * randn(rng), heat * randn(rng)
    end
    extra = round(Int, 30X / w)
    @assert abs(extra * w - 30X) <= w / 2
    extended = H.ParticleSet{1,Float64}(20_000 + extra)
    extended.weight .= w
    extended.x[1][1:20_000] .= ps.x[1] .+ 30
    for j = 1:3
        extended.v[j][1:20_000] .= ps.v[j]
    end
    rng = MersenneTwister(seed + 2000)
    for i = 20_001:length(extended.weight)
        extended.x[1][i] = 30 * rand(rng)
        extended.v[1][i] = -10 / X + sqrt(X / 2) * randn(rng)
        extended.v[2][i], extended.v[3][i] = sqrt(X / 2) * randn(rng), sqrt(X / 2) * randn(rng)
    end
    return (; jump, short = ps, long = extended)
end

function prepare(seed, load, L)
    X = load.jump.X
    ps = deepcopy(L == 30 ? load.short : load.long)
    pe = load.jump.down.p - X * (X / 2)
    sh = H.PerpShock(
        round(Int, L / 0.15) + 1,
        L;
        Te = 0.5,
        γe = 5 / 3,
        η = 1e-4 * 10 / 6 * 7.8e3,
        τ = 10.0,
        B0 = 1.0,
        closure = :energy,
        κe = 0.02,
    )
    share(x) = clamp(L - 7.5 - x, 0.0, 1.0)
    sh.Bz .= 1 .+ (X - 1) .* share.(sh.x)
    H.init_shock!(sh, ps)
    sh.pe .= 0.5 .+ (pe - 0.5) .* share.(sh.x)
    H.compute_E!(sh)
    bc = H.LeroyBoundary(
        MersenneTwister(seed + 1000);
        V1 = 10.0,
        vthi = sqrt(0.5),
        V2 = 10 / X,
        vth2 = sqrt(X / 2),
        B_down = X,
        p_up = 10 / X / H.flux_per_density(10 / X, sqrt(X / 2)),
        pe_down = pe,
    )
    H._require_stable_shock_diffusion("arrival replay", sh, DT / 2)
    return sh, ps, bc
end

# Keep downstream events from one record and upstream events from the other.
# Where possible preserve the insertion order as well.
function combine(up, down)
    arrivals = Velocity[]
    j = 1
    for v in down
        if v[1] > 0
            push!(arrivals, v)
        else
            while j <= length(up) && up[j][1] > 0
                j += 1
            end
            if j <= length(up)
                push!(arrivals, up[j])
                j += 1
            end
        end
    end
    for i = j:length(up)
        up[i][1] < 0 && push!(arrivals, up[i])
    end
    @assert filter(v -> v[1] < 0, arrivals) == filter(v -> v[1] < 0, up)
    @assert filter(v -> v[1] > 0, arrivals) == filter(v -> v[1] > 0, down)
    return arrivals
end

function admit!(ps, L, slots, arrivals, nextid)
    original = length(ps.weight)
    total = original + length(arrivals) - length(slots)
    columns = (ps.x[1], ps.v..., ps.weight, ps.id, ps.tag)
    if total > original
        foreach(a -> resize!(a, total), columns)
        for i = (original+1):total
            ps.weight[i] = ps.weight[1]
            ps.id[i] = nextid[]
            nextid[] += 1
            ps.tag[i] = 0
            push!(slots, i)
        end
    elseif total < original
        n = original
        for j = length(slots):-1:(length(arrivals)+1)
            i = slots[j]
            for a in columns
                a[i] = a[n]
            end
            n -= 1
        end
        @assert n == total
        foreach(a -> resize!(a, total), columns)
    end
    for (j, v) in enumerate(arrivals)
        i = slots[j]
        ps.x[1][i] = v[1] < 0 ? L - OFFSET : OFFSET
        ps.v[1][i], ps.v[2][i], ps.v[3][i] = v
    end
end

function step!(sh, ps, bc, slots, arrivals, nextid, record)
    L = sh.x[end]
    rng = H._shock_trial_rng!(sh.work, bc.rng)
    counts = H._shock_transaction!(sh, ps, bc.rng, rng) do trial
        sh.Bz[1], sh.Bz[end] = bc.B_down, sh.B0
        sh.pe[1], sh.pe[end] = bc.pe_down, sh.pe[end-1]
        H.compute_E!(sh)
        @assert iszero(sh.Dpe[end])
        H._push_shock_ions!(sh, trial, DT)
        empty!(slots)
        xp = trial.x[1]
        upstream = 0
        @inbounds for i in eachindex(xp)
            if xp[i] < 0 || xp[i] > L
                push!(slots, i)
                upstream += xp[i] > L
            end
        end
        leaving = length(slots)
        before = length(xp)
        if record
            H._recycle_shock_ions!(trial, L, bc, rng)
            @assert isempty(arrivals)
            for i in slots
                v = ntuple(j -> trial.v[j][i], 3)
                @assert !iszero(v[1])
                push!(arrivals, v)
                xp[i] = v[1] < 0 ? L - OFFSET : OFFSET
            end
        else
            admit!(trial, L, slots, arrivals, nextid)
        end
        @assert length(xp) == before - leaving + length(arrivals)
        H.deposit_moments!(sh, trial)
        @assert minimum(sh.n) > sh.nfloor
        for _ = 1:2
            H._rk4_bz_leroy!(sh, DT / 2, bc.B_down, bc.τ_down, true)
            G.pressure!(sh, DT / 2)
        end
        H.compute_E!(sh)
        @assert iszero(sh.Dpe[end])
        entered = count(v -> v[1] < 0, arrivals)
        return (upstream, leaving - upstream, entered, length(arrivals) - entered)
    end
    return counts
end

function simulate(seed, load, L, tape, record)
    sh, ps, bc = prepare(seed, load, L)
    slots = Int[]
    nextid = Ref(length(ps.weight) + 1)
    rows = Tuple[]
    for t = 1:102
        counts = (0, 0, 0, 0)
        for k = 1:20
            events = tape[20*(t-1)+k]
            counts = counts .+ step!(sh, ps, bc, slots, events, nextid, record)
        end
        @assert maximum(sh.Bz) < 10bc.B_down
        q = G._leroy_quantities(sh, ps, 10.0, bc.B_down, 1.0)
        @assert all(isfinite, q)
        push!(
            rows,
            (t / 10, length(ps.weight), counts..., sh.n[end], sh.pe[end], sh.n[1], sh.ux[1], q...),
        )
    end
    @assert allunique(ps.id)
    return rows
end

function run(path)
    ispath(path) && error("output already exists")
    open(path, "w") do io
        println(
            io,
            "seed\tlength\tinlet\toutlet\ttime\tmarkers\texit_up\texit_down\tenter_up\tenter_down\tinlet_n\tinlet_pe\toutlet_n\toutlet_ux\tovershoot\tpotential\treflected_fraction",
        )
        for seed = 1:8
            load = initial(seed)
            tapes = Dict(L => [Velocity[] for _ = 1:2040] for L in (30, 60))
            for (L, up, down) in
                ((30, 30, 30), (60, 60, 60), (30, 60, 30), (60, 30, 60), (30, 60, 60), (60, 30, 30))
                record = L == up == down
                tape = record ? tapes[L] : combine.(tapes[up], tapes[down])
                result = @timed simulate(seed, load, Float64(L), tape, record)
                for row in result.value
                    println(io, join((seed, L, up, down, row...), '\t'))
                end
                println((; seed, L, up, down, result.time, result.bytes, peak = Int(Sys.maxrss())))
                flush(io)
                flush(stdout)
                if record && seed == 1
                    replay = combine.(tape, tape)
                    @assert replay == tape
                    check = @timed simulate(seed, load, Float64(L), replay, false)
                    @assert check.value == result.value
                    println((; self_replay = L, check.time, check.bytes, peak = Int(Sys.maxrss())))
                end
            end
        end
    end
    println(G.evidence)
end

run(only(ARGS))
end
