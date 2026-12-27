# Compare the original and edge-averaged Joule source on the exact Case 25 trajectories.
# The production integrator and all upstream inputs stay unchanged.
module HeatingTrial
import HybridPlasmaPIC as H
using LinearAlgebra
BLAS.set_num_threads(1)
H.FFTW.set_num_threads(1)
@assert Threads.nthreads() == BLAS.get_num_threads() == H.FFTW.get_num_threads() == 1
@assert VERSION >= v"1.13"

mutable struct Heat
    edge::Bool
    stages::Int
    faces::Float64
    central::Float64
    wall::Float64
    deficit::Float64
    worst::Float64
    floors::Int
end
const current = Ref{Heat}()

# The independent identity at the frozen B field is the loss of magnetic
# energy from the second difference plus power supplied at the fixed ends.
function budget!(q, sh, h)
    (; Bz, η, s) = sh
    d = s.dx
    first = (Bz[2] - Bz[1]) / d
    last = (Bz[end] - Bz[end-1]) / d
    wall = η * d * (first^2 + last^2) / 2
    inward = η * (Bz[end] * last - Bz[1] * first)
    central = missing_heat = loss = 0.0
    for i = 2:(s.n-1)
        curvature = Bz[i+1] - 2Bz[i] + Bz[i-1]
        loss -= η * Bz[i] * curvature / d
        missing_heat += η * curvature^2 / (4d)
        central += η * (Bz[i+1] - Bz[i-1])^2 / (4d)
    end
    faces = sum(i -> η * (Bz[i+1] - Bz[i])^2 / d, 1:(s.n-1))
    defect = max(abs(faces - loss - inward), abs(faces - wall - central - missing_heat))
    q.worst = max(q.worst, defect / max(faces, 1.0))
    q.stages += 1
    q.faces += h * faces
    q.wall += h * wall
    q.central += h * central
    q.deficit += h * missing_heat
    return faces - wall, central
end

# Only the term stored in sh.Fb changes. Each interior control volume
# receives half of the heat from each neighboring edge.
function advance_pressure!(q, sh, h, down)
    interior, central = budget!(q, sh, h)
    if !q.edge
        H._rk4_pe_energy!(sh, h, down, true)
        computed = sum(@view sh.Fb[2:end-1]) * sh.s.dx / (sh.γe - 1)
        q.worst = max(q.worst, abs(computed - central) / max(1.0, central))
        q.floors += count(==(sh.nfloor * sh.Te), sh.pe)
        return
    end
    (; Bz, pe, s, γe) = sh
    sh.Fb[1] = sh.Fb[end] = 0.0 # fixed reservoir endpoints have zero rate
    for i = 2:(s.n-1)
        minus = (Bz[i] - Bz[i-1]) / s.dx
        plus = (Bz[i+1] - Bz[i]) / s.dx
        sh.Fb[i] = (γe - 1) * sh.η * (minus^2 + plus^2) / 2
    end
    computed = sum(sh.Fb) * s.dx / (γe - 1)
    q.worst = max(q.worst, abs(computed - interior) / max(1.0, abs(interior)))
    H._pe_energy_rhs!(sh.k1, pe, sh, γe)
    @. sh.tmp = pe + h / 2 * sh.k1
    H._pe_energy_rhs!(sh.k2, sh.tmp, sh, γe)
    @. sh.tmp = pe + h / 2 * sh.k2
    H._pe_energy_rhs!(sh.k3, sh.tmp, sh, γe)
    @. sh.tmp = pe + h * sh.k3
    H._pe_energy_rhs!(sh.k4, sh.tmp, sh, γe)
    @. pe += h / 6 * (sh.k1 + 2sh.k2 + 2sh.k3 + sh.k4)
    pf = sh.nfloor * sh.Te
    for i in eachindex(pe)
        if pe[i] <= pf
            pe[i] = pf
            q.floors += 1
        end
    end
    pe[1], pe[end] = down, sh.Te
    return nothing
end

# Local owner for the included Case 25 driver. The numerical stages
# outside pressure heating share the production methods and configuration.
function step_leroy_shock!(sh, ps, dt; NB, bc, fixed_states, reinjection)
    @assert fixed_states === :both && reinjection === :remaining_drift
    @assert NB == 2 && sh.closure === :energy
    q = current[]
    h = dt / NB
    _, _, params, _, _ = H._leroy_step_inputs(sh, bc, dt, NB, fixed_states, reinjection)
    rng = H._shock_trial_rng!(sh, ps, bc.rng)
    @assert all(x -> 0 <= x <= sh.x[end], ps.x[1])
    H._shock_transaction!(sh, ps, bc.rng, rng) do trial
        sh.Bz[1], sh.Bz[end] = bc.B_down, sh.B0
        sh.pe[1], sh.pe[end] = bc.pe_down, sh.Te
        H.compute_E!(sh)
        H._push_shock_ions!(sh, trial, dt)
        H._recycle_shock_ions!(trial, sh.x[end], params, rng, dt)
        H.deposit_moments!(sh, trial)
        for _ = 1:NB
            H._rk4_bz_leroy!(sh, h, bc.B_down, bc.τ_down, true)
            advance_pressure!(q, sh, h, bc.pe_down)
        end
        H.compute_E!(sh)
    end
    return sh
end

const root = pkgdir(H)
include(joinpath(root, "validation", "25_leroy1982_perp_shock", "published.jl"))
@assert step_leroy_shock! !== H.step_leroy_shock!
const control = joinpath(
    root,
    "benchmark",
    "measurements",
    "shock_boundary_2026_12_27",
    "production",
    "campaign",
)

function manufactured()
    sh = PerpShock(5, 1.0; Te = 1, η = 1, τ = 0, B0 = 1, κe = 0, closure = :energy)
    sh.Bz .= (1, 1, 2, 1, 1)
    sh.pe .= 1
    sh.n .= 1
    H._bz_rhs_leroy!(sh.k1, sh.Bz, sh, 1.0, 1.0, true)
    loss = -sum(sh.s.H .* sh.Bz .* sh.k1)
    q = Heat(true, 0, 0, 0, 0, 0, 0, 0)
    budget!(q, sh, 1.0)
    @assert q.faces == 8 && q.wall == 0 && q.central == 2 && q.deficit == 6
    H._rk4_pe_energy!(sh, 1 / 16, 1.0, true)
    gain = sum(sh.s.H .* (sh.pe .- 1)) * 16 / (sh.γe - 1)
    println((; loss, gain, discrepancy = loss - gain))

    @assert loss == 8 && gain ≈ 2
end

function campaign(out)
    manufactured()
    mkpath(out)
    failures = String[]
    for (name, MA, eta_table, samples) in (
        ("table1", 6.0, 1.2e-4, _LEROY_SAMPLES),
        ("table4_MA_10", 10.0, 1e-4 * 10 / 6, _LEROY_MACH_SAMPLES),
    )
        reference = readlines(joinpath(control, "25_leroy1982_$(name)_histories.tsv"))[2:end]
        @assert length(reference) == length(samples) * 8
        for edge in (false, true)
            tag = (edge ? "edge_" : "control_") * name
            histories = Vector{NTuple{3,Float64}}[]
            open(joinpath(out, tag * "_history.tsv"), "w") do data
                println(data, "seed\ttime\tovershoot\tpotential\treflected_fraction")
                open(joinpath(out, tag * "_energy.tsv"), "w") do ledger
                    println(
                        ledger,
                        "seed\tstages\tfaces\twall\tcentral\tdeficit\tworst\tfloor_contacts",
                    )
                    for seed = 1:8
                        q = current[] = Heat(edge, 0, 0, 0, 0, 0, 0, 0)
                        measurement = @timed _leroy_history(;
                            seed,
                            MA,
                            eta_table,
                            samples,
                            fixed_states = :both,
                            reinjection = :remaining_drift,
                        )
                        history = measurement.value
                        @assert length(history) == length(samples)
                        @assert q.worst < 1.0e-11 && q.floors == 0
                        push!(histories, history)
                        for (j, t) in enumerate(samples)
                            row = (seed, t / 10, history[j]...)
                            if !edge
                                k = (seed - 1) * length(samples) + j
                                @assert parse.(Float64, split(reference[k], '\t')) == collect(row)
                            end
                            println(data, join(row, '\t'))
                        end
                        println(
                            ledger,
                            join(
                                (
                                    seed,
                                    q.stages,
                                    q.faces,
                                    q.wall,
                                    q.central,
                                    q.deficit,
                                    q.worst,
                                    q.floors,
                                ),
                                '\t',
                            ),
                        )
                        flush(data)
                        flush(ledger)
                        println((;
                            tag,
                            seed,
                            measurement.time,
                            measurement.bytes,
                            peak = Int(Sys.maxrss()),
                            q,
                        ))
                        flush(stdout)
                    end
                end
            end
            estimates = _leroy_average(histories, samples)
            println((; tag, estimates))
            mach, reflected, potential = last(_LEROY_MACH)
            @assert mach == 10
            limits =
                MA == 6 ? collect(zip(_LEROY_TABLE1...)) :
                [
                    (0.0, Inf),
                    (potential[1], potential[2] + _LEROY_READING),
                    (reflected[1], reflected[2] + _LEROY_READING),
                ]
            for j in eachindex(limits)
                value, threshold = limits[j]
                isfinite(threshold) || continue
                if abs(estimates[j].value - value) > threshold
                    push!(failures, tag * "_" * _LEROY_NAMES[j])
                end
            end
        end
    end
    println((; failures))
    isempty(failures) || error("One or more original published limits failed")
end

if abspath(PROGRAM_FILE) == @__FILE__
    campaign(only(ARGS))
end
end
