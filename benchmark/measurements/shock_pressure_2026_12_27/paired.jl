# A centered magnetic force and induction pair preserving constant total pressure.
module BalancedShock
import HybridPlasmaPIC as H
using LinearAlgebra
BLAS.set_num_threads(1)
H.FFTW.set_num_threads(1)
@assert Threads.nthreads() == BLAS.get_num_threads() == H.FFTW.get_num_threads() == 1

mutable struct Ledger
    control::Bool
    count::Int
    worst::Float64
end
const ledger = Ref(Ledger(false, 0, 0))

function forces!(sh)
    H.compute_E!(sh)
    (; n, Bz, Dpe, tmp, DF, s) = sh
    @. tmp = Bz^2 / 2
    H.sbp_deriv!(DF, tmp, s)
    for i in eachindex(n)
        invn = 1 / max(n[i], sh.nfloor)
        sh.Ex[i] = -sh.uy[i] * Bz[i] - DF[i] * invn - Dpe[i] * invn
    end
    return sh
end

function induction!(rate, field, sh)
    (; ux, s, Fb, d2) = sh
    H._d2narrow!(d2, field, s.dx)
    q = ledger[]
    for i = 1:(s.n-1)
        a, b = field[i], field[i+1]
        u, v = ux[i], ux[i+1]
        Fb[i] = (u + v) * (a + b) / 4
        jump = (v * b^2 - u * a^2) / 2
        exchange = (v - u) * (a^2 + b^2) / 4 + (b - a) * Fb[i]
        residual = abs(jump - exchange) / max(1.0, abs(v * b^2), abs(u * a^2))
        q.worst = max(q.worst, residual)
    end
    q.count += 1
    rate[1] = rate[end] = 0
    for i = 2:(s.n-1)
        rate[i] = -(Fb[i] - Fb[i-1]) / s.dx + sh.η * d2[i]
    end
    return rate
end

function field!(sh, h)
    (; Bz, k1, k2, k3, k4, tmp) = sh
    induction!(k1, Bz, sh)
    @. tmp = Bz + h / 2 * k1
    induction!(k2, tmp, sh)
    @. tmp = Bz + h / 2 * k2
    induction!(k3, tmp, sh)
    @. tmp = Bz + h * k3
    induction!(k4, tmp, sh)
    @. Bz += h / 6 * (k1 + 2k2 + 2k3 + k4)
end

function step_leroy_shock!(sh, ps, dt; NB, bc, fixed_states, reinjection)
    @assert fixed_states === :both && reinjection === :remaining_drift
    @assert NB == 2 && sh.closure === :energy
    ledger[].control && return H.step_leroy_shock!(sh, ps, dt; NB, bc, fixed_states, reinjection)
    _, _, params, _, _ = H._leroy_step_inputs(sh, bc, dt, NB, fixed_states, reinjection)
    @assert all(x -> 0 <= x <= sh.x[end], ps.x[1])
    rng = H._shock_trial_rng!(sh, ps, bc.rng)
    H._shock_transaction!(sh, ps, bc.rng, rng) do trial
        sh.Bz[1], sh.Bz[end] = params.B_down, sh.B0
        sh.pe[1], sh.pe[end] = params.pe_down, sh.Te
        forces!(sh)
        H._push_shock_ions!(sh, trial, dt)
        H._recycle_shock_ions!(trial, sh.x[end], params, rng, dt)
        H.deposit_moments!(sh, trial)
        for _ = 1:NB
            field!(sh, dt / NB)
            H._rk4_pe_energy!(sh, dt / NB, params.pe_down, true)
        end
        forces!(sh)
    end
    return sh
end

include(joinpath(pkgdir(H), "validation", "25_leroy1982_perp_shock", "published.jl"))
@assert step_leroy_shock! !== H.step_leroy_shock!

function manufactured()
    sh = PerpShock(5, 1.0; Te = 2, η = 0, τ = 0, B0 = 1, κe = 0, closure = :energy)
    sh.n .= 1
    sh.Bz .= (1, 1, 2, 1, 1)
    sh.pe .= 2.5 .- sh.Bz .^ 2 ./ 2
    H.compute_E!(sh)
    @assert sh.Ex == [0, 1, 0, -1, 0]
    forces!(sh)
    @assert all(iszero, sh.Ex)
    # Both endpoints and the neighboring nodes have zero speed. Magnetic
    # work and the ion work from the magnetic force must sum to zero.
    sh.pe .= 1
    sh.ux .= (0, 0, -2, 0, 0)
    sh.Bz .= (1, 1, 3, 2, 1)
    forces!(sh)
    induction!(sh.k1, sh.Bz, sh)
    magnetic = sum(sh.s.H .* sh.Bz .* sh.k1)
    kinetic = sum(sh.s.H .* sh.n .* sh.ux .* sh.Ex)
    @assert magnetic == -kinetic && !iszero(kinetic)
    println((; magnetic, kinetic))
end

function run(out)
    manufactured()
    mkpath(out)
    failures = String[]
    M, reflected, potential = last(_LEROY_MACH)
    @assert M == 10
    table4 = (
        (2, potential[1], potential[2] + _LEROY_READING),
        (3, reflected[1], reflected[2] + _LEROY_READING),
    )
    table1 = collect(zip(1:3, _LEROY_TABLE1...))
    for control in (true, false),
        (run, MA, eta_table, samples, gates) in (
            ("table1", 6.0, 1.2e-4, _LEROY_SAMPLES, table1),
            ("table4_MA_10", 10.0, 1e-4 * 10 / 6, _LEROY_MACH_SAMPLES, table4),
        )

        name = (control ? "control_" : "balanced_") * run
        source = joinpath(
            pkgdir(H),
            "benchmark",
            "measurements",
            "shock_boundary_2026_12_27",
            "production",
            "campaign",
            "25_leroy1982_$(run)_histories.tsv",
        )
        reference = readlines(source)[2:end]
        @assert length(reference) == 8 * length(samples)
        histories = Vector{NTuple{3,Float64}}[]
        open(joinpath(out, name * "_history.tsv"), "w") do io
            println(io, "seed\ttime\tovershoot\tpotential\treflected_fraction")
            for seed = 1:8
                q = ledger[] = Ledger(control, 0, 0)
                measurement = @timed _leroy_history(;
                    seed,
                    MA,
                    eta_table,
                    samples,
                    fixed_states = :both,
                    reinjection = :remaining_drift,
                )
                @assert q.count == (control ? 0 : last(samples) * 160) && q.worst < 1.0e-13
                history = measurement.value
                push!(histories, history)
                for (j, t) in enumerate(samples)
                    row = (seed, t / 10, history[j]...)
                    if control
                        k = (seed - 1) * length(samples) + j
                        @assert parse.(Float64, split(reference[k], '\t')) == collect(row)
                    end
                    println(io, join(row, '\t'))
                end
                flush(io)
                println((;
                    name,
                    seed,
                    q.count,
                    q.worst,
                    measurement.time,
                    measurement.bytes,
                    peak = Int(Sys.maxrss()),
                ))
                flush(stdout)
            end
        end
        estimates = _leroy_average(histories, samples)
        println((; name, estimates))
        for (j, target, limit) in gates
            if abs(estimates[j].value - target) > limit
                push!(failures, name * "_" * _LEROY_NAMES[j])
            end
        end
    end
    println((; failures))
    isempty(failures) || error("Original limits failed")
end
if abspath(PROGRAM_FILE) == @__FILE__
    run(only(ARGS))
end
end
