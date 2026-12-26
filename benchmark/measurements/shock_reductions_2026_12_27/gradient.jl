# Benchmark-only boundary experiment. See gradient_contract.md.
module GradientExperiment
import HybridPlasmaPIC as H

mutable struct Evidence
    steps::Int
    floors::Int
    minpressure::Float64
    maxpressure::Float64
    worst::Float64
end
const evidence = Evidence(0, 0, Inf, -Inf, 0.0)

# Integrate equation (6) on the interior control volumes independently
# of the node rates. The right endpoint is tied to its adjacent node.
function energy_rate(sh, p)
    u, B, dx, gm = sh.ux, sh.Bz, sh.s.dx, sh.γe - 1
    left, right = (u[1] + u[2]) / 2, (u[end-1] + u[end]) / 2
    # Van Leer donor at the left face, evaluated from first differences.
    a, b = p[2] - p[1], p[3] - p[2]
    correction = a * b > 0 ? a * b / (a + b) : 0.0
    donor = left > 0 ? p[1] : p[2] - correction
    flux = left * donor - right * p[end]
    heat = sh.κe * (p[1] - p[2]) / dx
    work = 0.0
    for i = 2:(length(p)-1)
        work += sh.η * (B[i+1] - B[i-1])^2 / (4dx) - p[i] * (u[i+1] - u[i-1]) / 2
    end
    return work + (flux + heat) / gm
end

function stage!(k, p, sh)
    @assert p[end] == p[end-1]
    H._pe_energy_rhs!(k, p, sh, sh.γe)
    k[end] = k[end-1]
    return energy_rate(sh, p)
end

function pressure!(sh, h)
    p, s, gm = sh.pe, sh.s, sh.γe - 1
    H.sbp_deriv!(sh.DBz, sh.Bz, s)
    @. sh.Fb = gm * sh.η * sh.DBz^2
    energy() = sum(i -> s.H[i] * p[i], eachindex(p)) / gm
    before, inlet = energy(), p[end]
    a = stage!(sh.k1, p, sh)
    @. sh.tmp = p + h / 2 * sh.k1
    b = stage!(sh.k2, sh.tmp, sh)
    @. sh.tmp = p + h / 2 * sh.k2
    c = stage!(sh.k3, sh.tmp, sh)
    @. sh.tmp = p + h * sh.k3
    d = stage!(sh.k4, sh.tmp, sh)
    @. p += h / 6 * (sh.k1 + 2sh.k2 + 2sh.k3 + sh.k4)
    pf, added = sh.nfloor * sh.Te, 0.0
    for i = 2:(s.n-1)
        if p[i] < pf
            added += s.dx * (pf - p[i]) / gm
            p[i] = pf
            evidence.floors += 1
        end
    end
    p[end] = p[end-1]
    after = energy()
    boundary = s.dx * (p[end] - inlet) / (2gm)
    predicted = h / 6 * (a + 2b + 2c + d) + boundary + added
    residual = abs(after - before - predicted) / max(1.0, abs(after), abs(before))
    @assert residual < 1e-10
    evidence.steps += 1
    evidence.minpressure = min(evidence.minpressure, p[end])
    evidence.maxpressure = max(evidence.maxpressure, p[end])
    evidence.worst = max(evidence.worst, residual)
end

# Local binding for the included Case 25 deck only. The package method
# table is unchanged. Its separate coarse driver still uses its own baths.
function step_leroy_shock!(sh, ps, dt; NB, bc, fixed_states)
    @assert fixed_states === :zero_gradient && NB == 2 && sh.closure === :energy
    h = dt / NB
    H._require_stable_shock_diffusion("gradient", sh, h)
    rng = H._shock_trial_rng!(sh.work, bc.rng)
    H._shock_transaction!(sh, ps, bc.rng, rng) do trial
        sh.Bz[1], sh.Bz[end] = bc.B_down, sh.B0
        sh.pe[1], sh.pe[end] = bc.pe_down, sh.pe[end-1]
        H.compute_E!(sh)
        @assert iszero(sh.Dpe[end])
        H._push_shock_ions!(sh, trial, dt)
        H._recycle_shock_ions!(trial, sh.x[end], bc, rng)
        H.deposit_moments!(sh, trial)
        for _ = 1:NB
            H._rk4_bz_leroy!(sh, h, bc.B_down, bc.τ_down, true)
            pressure!(sh, h)
            @assert sh.Bz[1] == bc.B_down && sh.Bz[end] == sh.B0 && sh.pe[1] == bc.pe_down
        end
        H.compute_E!(sh)
        @assert iszero(sh.Dpe[end])
    end
    return sh
end

include(joinpath(pkgdir(H), "validation", "25_leroy1982_perp_shock", "run.jl"))
@assert step_leroy_shock! !== H.step_leroy_shock!
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
if abspath(PROGRAM_FILE) == @__FILE__
    try
        results =
            @timed case_25_leroy1982_perp_shock(mkdir(only(ARGS)); fixed_states = :zero_gradient)
        println((; results.time, results.bytes, peak_bytes = Int(Sys.maxrss())))
        @assert length(results.value) == 24
        failures = [row.metric for row in results.value if row.status != "pass"]
        println((; failures))
        isempty(failures) || error("Case 25 missed one or more original limits")
    finally
        println(evidence)
    end
end
end
