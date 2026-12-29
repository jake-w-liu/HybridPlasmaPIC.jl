# Reorder the step indices of the imposed upstream stream. See contract.md.
module RateReplay
import HybridPlasmaPIC as H
using LinearAlgebra, Random
BLAS.set_num_threads(1)
H.FFTW.set_num_threads(1)
@assert Threads.nthreads() == BLAS.get_num_threads() == H.FFTW.get_num_threads() == 1
const Row = NTuple{4,Float64} # x and velocities after crossing
mutable struct Tape
    mode::Symbol
    step::Int
    slots::Vector{Int}
    atstep::Vector{Vector{Row}}
    arrivals::Vector{Row}
    samples::Vector{NTuple{16,Float64}}
    id::Int
    up::Int
    down::Int
    loss::Int
    inlet_exit::Int
    injected::Int
    initial::Int
end
Tape() = Tape(:native, 0, Int[], Vector{Row}[], Row[], NTuple{16,Float64}[], 0, 0, 0, 0, 0, 0, 0)
const current = Ref{Tape}()
function reset!(t, mode)
    t.mode = mode
    t.step = t.id = t.up = t.down = t.loss = t.inlet_exit = t.injected = t.initial = 0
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
    return nothing
end
function intervene!(t, p)
    raw = t.atstep[t.step]
    rows = if t.mode === :replay
        raw
    elseif t.mode === :flat
        # Match all positions, velocities, marker weights and total counts.
        # At most half a marker separates this count from a uniform cadence.
        K, N = length(t.atstep), length(t.arrivals)
        n = div(2 * t.step * N + K, 2 * K)
        @assert abs(2 * (K * n - t.step * N)) <= K
        out = filter(r -> r[2] > 0, raw)
        append!(out, @view t.arrivals[t.injected+1:n])
        @assert n == t.injected + count(r -> r[2] < 0, out)
        out
    else
        error("unexpected intervention")
    end
    arrive!(t, p, rows)
    for (j, r) in enumerate(rows)
        i = t.slots[j]
        @assert r == (p.x[1][i], p.v[1][i], p.v[2][i], p.v[3][i])
    end
    return rows
end
function step_leroy_shock!(sh, ps, dt; NB, bc, fixed_states, reinjection = :fixed_offset)
    fixed = fixed_states === :both
    @assert fixed == (reinjection === :remaining_drift)
    @assert fixed_states in (:none, :both) && NB == 2
    _, _, params, _, _ = H._leroy_step_inputs(sh, bc, dt, NB, fixed_states, reinjection)
    t = current[]
    t.step += 1
    t.step == 1 && (t.initial = t.id = length(ps.weight))
    L = sh.x[end]
    rng = H._shock_trial_rng!(sh, ps, bc.rng)
    H._shock_transaction!(sh, ps, bc.rng, rng) do p
        if fixed
            sh.Bz[1], sh.Bz[end] = bc.B_down, sh.B0
            sh.pe[1], sh.pe[end] = bc.pe_down, sh.Te
            H.compute_E!(sh)
        end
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
            H._recycle_shock_ions!(p, L, params, rng, fixed ? dt : nothing, (x = ps.x[1], dt = dt))
            entries = Row[]
            for i in t.slots
                v = ntuple(k -> p.v[k][i], 3)
                push!(entries, (p.x[1][i], v...))
                v[1] < 0 && push!(t.arrivals, last(entries))
            end
            push!(t.atstep, entries)
            entries
        else
            intervene!(t, p)
        end
        t.loss += leaving
        up = count(x -> x[2] < 0, rows)
        t.up += up
        t.down += length(rows) - up
        t.injected += up
        H.deposit_moments!(sh, p)
        @assert minimum(sh.n) > sh.nfloor
        for k = 1:NB
            H._rk4_bz_leroy!(sh, dt / NB, bc.B_down, bc.τ_down, fixed)
            H._rk4_pe_energy!(sh, dt / NB, bc.pe_down, fixed)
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
            q = _leroy_potential_terms(sh, bc.V1, bc.B_down)
            push!(
                t.samples,
                (
                    n,
                    t.up,
                    t.down,
                    t.loss,
                    t.inlet_exit,
                    sh.n[end],
                    sh.n[1],
                    x[k],
                    x[peak],
                    sh.Bz[peak],
                    w,
                    sh.pe[end],
                    q...,
                ),
            )
            @assert all(wi -> wi == w, p.weight)
            t.initial = n
            t.up = t.down = t.loss = t.inlet_exit = 0
        end
    end
    return sh
end
const case25 = joinpath(pkgdir(H), "validation", "25_leroy1982_perp_shock")
include(joinpath(case25, "published.jl"))
include(joinpath(case25, "boundary_controls.jl"))
@assert step_leroy_shock! !== H.step_leroy_shock!
function execute(path, ns; modes = (:native, :replay, :flat))
    println((VERSION, Threads.nthreads(), BLAS.get_num_threads(), pkgdir(H)))
    isfile(path) && error("output exists")
    open(path, "w") do io
        println(
            io,
            "policy\trun\tseed\tmode\ttime\tmarkers\tup\tdown\tloss\tinlet_exit\tinlet_n\toutlet_n\tramp\tbpeak\tBmax\tweight\tinlet_pe\teq7\tmagnetic\tpressure\tion_drift\tovershoot\tpotential\treflected_fraction",
        )
        for policy in (:historical, :fixed),
            (run, MA, eta_table, samples) in (
                ("table1", 6.0, 1.2e-4, _LEROY_SAMPLES),
                ("table4_MA_10", 10.0, 1e-4 * 10 / 6, _LEROY_MACH_SAMPLES),
            )

            bench = joinpath(pkgdir(H), "benchmark", "measurements")
            base = "25_leroy1982_$(run)_histories"
            historical = policy === :historical
            refpath =
                historical ? joinpath(bench, "leroy_2026_12_27", "run-none", base * ".csv") :
                joinpath(
                    bench,
                    "shock_boundary_2026_12_27",
                    "production",
                    "campaign",
                    base * ".tsv",
                )
            raw = [split(r, historical ? ',' : '\t') for r in readlines(refpath)[2:end]]
            fixed_states = historical ? :none : :both
            reinjection = historical ? :fixed_offset : :remaining_drift
            for seed = 1:ns
                t = current[] = Tape()
                reference =
                    [Tuple(parse.(Float64, r[3:5])) for r in raw if parse(Int, r[1]) == seed]
                native = similar(t.samples)
                for mode in modes
                    mode === :replay && seed > 1 && continue
                    reset!(t, mode)
                    obs = @timed _leroy_history(;
                        MA,
                        eta_table,
                        seed,
                        samples,
                        fixed_states,
                        reinjection,
                    )
                    mode in (:native, :replay) && @assert obs.value == reference
                    @assert length(t.samples) == last(samples)
                    if mode === :native
                        native = copy(t.samples)
                    elseif mode === :replay
                        @assert native == t.samples
                    end
                    @assert t.injected == length(t.arrivals)
                    @assert t.step == length(t.atstep)
                    for i = 1:last(samples)
                        q = i in samples ? obs.value[i-first(samples)+1] : ntuple(_ -> repr(""), 3)
                        println(
                            io,
                            join((policy, run, seed, mode, i / 10, t.samples[i]..., q...), '\t'),
                        )
                    end
                    flux = sum(r -> r[2] * r[11], t.samples) / (MA * last(samples) * 0.1)
                    averages = ntuple(j -> sum(r -> r[j], obs.value) / length(samples), 3)
                    println((;
                        policy,
                        run,
                        seed,
                        mode,
                        averages,
                        flux,
                        obs.time,
                        peakMB = Int(Sys.maxrss()) ÷ 10^6,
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
