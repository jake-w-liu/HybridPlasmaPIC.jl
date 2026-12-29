module InletRate
import HybridPlasmaPIC as H
using LinearAlgebra, Random
BLAS.set_num_threads(1)
const Row = NTuple{4,Float64} # x and velocities after crossing
mutable struct Tape
    mode::Symbol
    step::Int
    slots::Vector{Int}
    atstep::Vector{Vector{Row}}
    arrivals::Vector{NTuple{3,Float64}}
    samples::Vector{NTuple{12,Float64}}
    added::Int
    id::Int
    up::Int
    down::Int
    loss::Int
    inlet_exit::Int
    injected::Int
    initial::Int
    rng::MersenneTwister
end
Tape(seed) = Tape(
    :native,
    0,
    Int[],
    Vector{Row}[],
    NTuple{3,Float64}[],
    NTuple{12,Float64}[],
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    MersenneTwister(4000 + seed),
)
const current = Ref{Tape}()
function reset!(t, mode)
    t.mode = mode
    t.step = t.id = t.up = t.down = t.loss = t.inlet_exit = t.injected = t.initial = t.added = 0
    empty!(t.samples)
end

function arrive!(t, p, rows)
    # Preserve the precise slot order if counts match.
    n = length(p.weight)
    slots = t.slots
    total = n + length(rows) - length(slots)
    cols = (p.x[1], p.v..., p.weight, p.id, p.tag)
    if total > n
        foreach(a -> resize!(a, total), cols)
        for i = n+1:total
            p.weight[i] = p.weight[1]
            p.id[i] = (t.id += 1)
            p.tag[i] = 0
            push!(slots, i)
        end
    elseif total < n
        for k = length(slots):-1:length(rows)+1
            i = slots[k]
            @assert i <= n
            for a in cols
                a[i] = a[n]
            end
            n -= 1
        end
        @assert n == total
        foreach(a -> resize!(a, total), cols)
    end
    for (j, r) in enumerate(rows)
        i = slots[j]
        p.x[1][i], p.v[1][i], p.v[2][i], p.v[3][i] = r
    end
    @assert length(p.weight) == total
end
function intervene!(t, p, L, dt, bc)
    raw = t.atstep[t.step]
    rows = if t.mode === :replay
        raw
    elseif t.mode === :uniform
        n = count(r -> r[2] < 0, raw)
        j = 0
        out = Row[]
        for r in raw
            if r[2] < 0
                j += 1
                push!(out, (L + dt * ((n - j + 0.5) / n) * r[2], r[2], r[3], r[4]))
            else
                push!(out, r)
            end
        end
        @assert j == n
        out
    elseif t.mode === :steady
        # One crossing per marker interval, midpoint phase. Use
        # the exact velocity tape until it ends, then extend it.
        w = p.weight[1]
        interval = w / bc.V1
        target = floor(Int, t.step * dt / interval + 0.5)
        out = filter(r -> r[2] > 0, raw)
        for i = t.injected+1:target
            vel = if i <= length(t.arrivals)
                t.arrivals[i]
            else
                t.added += 1
                (
                    -H.flux_speed(t.rng, bc.V1, bc.vthi),
                    bc.vthi * randn(t.rng),
                    bc.vthi * randn(t.rng),
                )
            end
            remaining = t.step * dt - (i - 0.5) * interval
            @assert -1e-13 <= remaining <= dt + 1e-13
            push!(out, (L + vel[1] * remaining, vel...))
        end
        @assert abs(target * w - t.step * dt * bc.V1) <= w * 0.50000001
        out
    else
        error("unexpected intervention")
    end
    arrive!(t, p, rows)
    return rows
end
function step_leroy_shock!(sh, ps, dt; NB, bc, fixed_states, reinjection)
    @assert fixed_states === :both && reinjection === :remaining_drift && NB == 2
    _, _, params, _, _ = H._leroy_step_inputs(sh, bc, dt, NB, fixed_states, reinjection)
    t = current[]
    t.step += 1
    t.step == 1 && (t.initial = t.id = length(ps.weight))
    L = sh.x[end]
    rng = H._shock_trial_rng!(sh, ps, bc.rng)
    H._shock_transaction!(sh, ps, bc.rng, rng) do p
        sh.Bz[1], sh.Bz[end] = bc.B_down, sh.B0
        sh.pe[1], sh.pe[end] = bc.pe_down, sh.Te
        H.compute_E!(sh)
        H._push_shock_ions!(sh, p, dt)
        empty!(t.slots)
        for i in eachindex(p.weight)
            x = p.x[1][i]
            if x < 0 || x > L
                push!(t.slots, i)
                t.inlet_exit += (x > L)
            end
        end
        leaving = length(t.slots)
        rows = if t.mode === :native
            H._recycle_shock_ions!(p, L, params, rng, dt, (x = ps.x[1], dt = dt))
            entries = Row[]
            for i in t.slots
                v = ntuple(k -> p.v[k][i], 3)
                push!(entries, (p.x[1][i], v...))
                v[1] < 0 && push!(t.arrivals, v)
            end
            push!(t.atstep, entries)
            entries
        else
            intervene!(t, p, L, dt, bc)
        end
        t.loss += leaving
        up = count(x -> x[2] < 0, rows)
        t.up += up
        t.down += length(rows) - up
        t.injected += up
        H.deposit_moments!(sh, p)
        @assert minimum(sh.n) > sh.nfloor
        for k = 1:NB
            H._rk4_bz_leroy!(sh, dt / NB, bc.B_down, bc.τ_down, true)
            H._rk4_pe_energy!(sh, dt / NB, bc.pe_down, true)
        end
        H.compute_E!(sh)
        if t.step % round(Int, 0.1 / dt) == 0
            x = sh.x
            k = findlast(>((1 + bc.B_down) / 2), sh.Bz)
            window = findall(<=(4.0), abs.(x .- x[k]))
            peak = window[argmax(sh.Bz[window])]
            n = length(p.weight)
            w = p.weight[1]
            @assert allunique(p.id)
            @assert n == t.initial + t.up + t.down - t.loss
            @assert abs(sum(sh.s.H .* sh.n) - n * w) < 1e-10
            push!(
                t.samples,
                (
                    n,
                    t.up,
                    t.down,
                    t.loss,
                    t.inlet_exit,
                    t.added,
                    sh.n[end],
                    sh.n[1],
                    x[k],
                    x[peak],
                    sh.Bz[peak],
                    w,
                ),
            )
            t.initial = n
            t.up = t.down = t.loss = t.inlet_exit = t.added = 0
        end
    end
    return sh
end
include(joinpath(pkgdir(H), "validation", "25_leroy1982_perp_shock", "published.jl"))
@assert step_leroy_shock! !== H.step_leroy_shock!
function execute(path, ns; modes = (:native, :replay, :uniform, :steady))
    println((VERSION, Threads.nthreads(), BLAS.get_num_threads(), pkgdir(H)))
    isfile(path) && error("output exists")
    open(path, "w") do io
        println(
            io,
            "run\tseed\tmode\ttime\tmarkers\tup\tdown\tloss\tinlet_exit\textra\tinlet_n\toutlet_n\tramp\tbpeak\tBmax\tweight\tovershoot\tpotential\treflected_fraction",
        )
        for (run, MA, eta_table, samples) in (
            ("table1", 6.0, 1.2e-4, _LEROY_SAMPLES),
            ("table4_MA_10", 10.0, 1e-4 * 10 / 6, _LEROY_MACH_SAMPLES),
        )
            refpath = joinpath(
                pkgdir(H),
                "benchmark",
                "measurements",
                "shock_boundary_2026_12_27",
                "production",
                "campaign",
                "25_leroy1982_$(run)_histories.tsv",
            )
            raw = [split(r, '\t') for r in readlines(refpath)[2:end]]
            for seed = 1:ns
                t = current[] = Tape(seed)
                reference =
                    [Tuple(parse.(Float64, r[3:5])) for r in raw if parse(Int, r[1]) == seed]
                for mode in modes
                    mode === :replay && seed > 1 && continue
                    reset!(t, mode)
                    obs = @timed _leroy_history(;
                        MA,
                        eta_table,
                        seed,
                        samples,
                        fixed_states = :both,
                        reinjection = :remaining_drift,
                    )
                    mode in (:native, :replay) && @assert obs.value == reference
                    @assert length(t.samples) == last(samples)
                    for i = 1:last(samples)
                        q = i in samples ? obs.value[i-first(samples)+1] : ntuple(_ -> repr(""), 3)
                        println(io, join((run, seed, mode, i / 10, t.samples[i]..., q...), '\t'))
                    end
                    flux = sum(r -> r[2] * r[12], t.samples) / (MA * last(samples) * 0.1)
                    extra = sum(r -> r[6], t.samples)
                    averages = ntuple(j -> sum(r -> r[j], obs.value) / length(samples), 3)
                    println((;
                        run,
                        seed,
                        mode,
                        averages,
                        flux,
                        extra,
                        obs.time,
                        peakMB = Sys.maxrss() ÷ 10^6,
                    ))
                    flush(io)
                    flush(stdout)
                end
            end
        end
    end
end
execute(ARGS[1], parse(Int, ARGS[2]))
end
