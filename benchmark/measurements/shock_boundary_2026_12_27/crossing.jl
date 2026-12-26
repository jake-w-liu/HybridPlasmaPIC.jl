# Partial drift at the two incoming boundaries, with the package flux sampler.
module Crossing
using Random
import HybridPlasmaPIC as H
include(joinpath(@__DIR__, "..", "shock_reductions_2026_12_27", "gradient.jl"))
const G = GradientExperiment
const slots = Tuple{Int,Float64}[]

function recycle!(ps, L, bc, rng, dt)
    x, v = ps.x[1], ps.v[1]
    empty!(slots)
    @inbounds for i in eachindex(x)
        if x[i] < 0 || x[i] > L
            # The Boris velocity is constant during its drift.
            dx = x[i] < 0 ? x[i] : x[i] - L
            remaining = dx / v[i]
            @assert remaining >= 0 && abs(dx) <= abs(dt * v[i]) + 4eps(L)
            push!(slots, (i, min(dt, remaining)))
        end
    end
    H._recycle_shock_ions!(ps, L, bc, rng)
    for (i, remaining) in slots
        offset = v[i] * remaining
        @assert abs(offset) < L
        x[i] = v[i] < 0 ? L + offset : offset
    end
end

# A uniform, cold, leftward stream fills a 30 d_i domain. The flight in one
# step is an integer number of marker spacings and shorter than one cell.
function free_stream()
    L, dx, dt = 30.0, 0.15, 0.005
    for speed in (4.0, 6.0, 8.0, 10.0)
        ps = H.ParticleSet{1,Float64}(6000)
        w = L / length(ps.weight)
        ps.x[1] .= ((1:6000) .- 0.5) .* w
        ps.weight .= w
        ps.v[1] .= -speed
        sh = H.PerpShock(
            201,
            L;
            Te = 0.5,
            γe = 5 / 3,
            η = 0.0,
            τ = speed,
            B0 = 1.0,
            closure = :energy,
            κe = 0.0,
        )
        bc = H.LeroyBoundary(
            MersenneTwister(1);
            V1 = speed,
            vthi = 0.0,
            V2 = speed,
            vth2 = 0.0,
            B_down = 1.0,
            p_up = 1.0,
            pe_down = 0.5,
        )
        H.deposit_moments!(sh, ps)
        @assert maximum(abs, sh.n .- 1) < 1e-12
        ps.x[1] .-= speed * dt
        original = deepcopy(ps)
        H._recycle_shock_ions!(original, L, bc, copy(bc.rng))
        H.deposit_moments!(sh, original)
        excess = sh.n[end] - 1
        d = dt * speed
        theory = d * (d - 2L * 1e-6) / dx^2
        @assert abs(excess - theory) < 1e-12 && excess > 0
        @assert abs(sh.n[end-1] - (1 - theory / 2)) < 1e-12
        recycle!(ps, L, bc, bc.rng, dt)
        @assert ps.v == original.v && ps.weight == original.weight && ps.id == original.id
        H.deposit_moments!(sh, ps)
        error = maximum(abs, sh.n .- 1)
        @assert error < 1e-12
        println((; speed, excess, theory, error))
    end
end

function step_leroy_shock!(sh, ps, dt; NB, bc, fixed_states)
    @assert fixed_states in (:both, :zero_gradient) && NB == 2 && sh.closure === :energy
    fixed = fixed_states === :both
    h = dt / NB
    H._require_stable_shock_diffusion("crossing", sh, h)
    rng = H._shock_trial_rng!(sh.work, bc.rng)
    original = length(ps.weight)
    H._shock_transaction!(sh, ps, bc.rng, rng) do trial
        sh.Bz[1], sh.Bz[end] = bc.B_down, sh.B0
        sh.pe[1], sh.pe[end] = bc.pe_down, fixed ? sh.Te : sh.pe[end-1]
        H.compute_E!(sh)
        H._push_shock_ions!(sh, trial, dt)
        recycle!(trial, sh.x[end], bc, rng, dt)
        @assert length(trial.weight) == original
        H.deposit_moments!(sh, trial)
        @assert minimum(sh.n) > sh.nfloor
        for _ = 1:NB
            H._rk4_bz_leroy!(sh, h, bc.B_down, bc.τ_down, true)
            if fixed
                H._rk4_pe_energy!(sh, h, bc.pe_down, true)
            else
                G.pressure!(sh, h)
            end
            @assert sh.Bz[1] == bc.B_down && sh.Bz[end] == sh.B0 && sh.pe[1] == bc.pe_down
        end
        H.compute_E!(sh)
        @assert fixed ? sh.pe[end] == sh.Te : iszero(sh.Dpe[end])
    end
    return sh
end

include(joinpath(pkgdir(H), "validation", "25_leroy1982_perp_shock", "run.jl"))
@assert step_leroy_shock! !== H.step_leroy_shock!
@assert Threads.nthreads() == BLAS.get_num_threads() == 1

function screen(path)
    ispath(path) && error("output already exists")
    open(path, "w") do io
        println(
            io,
            "pressure\tMA\tseed\ttime\tovershoot\tpotential\treflected_fraction\tinlet_n\tinlet_pe\toutlet_n\toutlet_ux",
        )
        for fixed_states in (:zero_gradient, :both), MA in (6, 10), seed = 1:8
            samples = MA == 6 ? _LEROY_SAMPLES : _LEROY_MACH_SAMPLES
            eta_table = MA == 6 ? 1.2e-4 : 1e-4 * 10 / 6
            observations = NTuple{4,Float64}[]
            function observe(sample, sh, B2)
                @assert sample == samples[length(observations)+1]
                push!(observations, (sh.n[end], sh.pe[end], sh.n[1], sh.ux[1]))
            end
            trial = @timed _leroy_history(;
                MA = Float64(MA),
                eta_table,
                seed,
                samples,
                fixed_states,
                observe,
            )
            @assert length(trial.value) == length(observations) == length(samples)
            for (t, row, extra) in zip(samples, trial.value, observations)
                @assert all(isfinite, row) && all(isfinite, extra)
                println(io, join((fixed_states, MA, seed, t / 10, row..., extra...), '\t'))
            end
            println((; fixed_states, MA, seed, trial.time, trial.bytes, peak = Int(Sys.maxrss())))
            flush(io)
            flush(stdout)
        end
    end
end

function full(fixed_states, path)
    result = @timed case_25_leroy1982_perp_shock(mkdir(path); fixed_states)
    @assert length(result.value) == 24
    failed = [row.metric for row in result.value if row.status != "pass"]
    println((; result.time, result.bytes, peak = Int(Sys.maxrss()), failed))
    isempty(failed) || error("Case 25 missed one or more original limits")
end

if abspath(PROGRAM_FILE) == @__FILE__
    free_stream()
    mode, path = ARGS
    try
        mode == "screen" ? screen(path) : full(Symbol(mode), path)
    finally
        println(G.evidence)
    end
end
end
