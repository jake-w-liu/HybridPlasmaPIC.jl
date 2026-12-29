module ExteriorFlux
import HybridPlasmaPIC as H
using LinearAlgebra
BLAS.set_num_threads(1)
H.FFTW.set_num_threads(1)
@assert Threads.nthreads() == BLAS.get_num_threads() == H.FFTW.get_num_threads() == 1
const case41 = joinpath(pkgdir(H), "validation", "41_open_hall_shock")
include(joinpath(pkgdir(H), "benchmark", "open_hall_shock_diffusion.jl"))

mutable struct Ledger
    stages::Int
    adv_left::Float64
    adv_right::Float64
    sat::Float64
    res_left::Float64
    res_right::Float64
    worst::Float64
    energy::Float64
end
function trace!(book, wall, inlet, sh, B, h)
    (; s, η, τ, B0, ux) = sh
    d2 = H._shock_diffusion!(sh, B)
    if wall
        d2[1] = 2 * (B[2] - B[1]) / s.dx^2
    end
    if inlet
        d2[end] = 2 * (B[end-1] - B[end]) / s.dx^2
    end
    left = wall ? 0.0 : -η * (B[2] - B[1]) / s.dx
    right = inlet ? 0.0 : η * (B[end] - B[end-1]) / s.dx
    book.worst = max(book.worst, abs(η * dot(s.H, d2) - left - right))
    loss = sum(i -> abs2(B[i+1] - B[i]), 1:length(B)-1) * η / s.dx
    rate = sum(i -> B[i] * s.H[i] * d2[i], eachindex(B)) * η
    book.energy = max(book.energy, abs(rate + loss - left * B[1] - right * B[end]))
    factor = h * (1, 2, 2, 1)[1+mod(book.stages, 4)] / 6
    book.adv_left += factor * ux[1] * B[1]
    book.adv_right -= factor * ux[end] * B[end]
    book.sat -= factor * τ * (B[end] - B0)
    book.res_left += factor * left
    book.res_right += factor * right
    book.stages += 1
    return d2
end
function simulate(data, profiles, setting, name, seed)
    inlet = name in (:inlet, :both)
    wall = name in (:wall, :both)
    book = Ledger(0, 0, 0, 0, 0, 0, 0, 0)
    counter = Ref(0)
    first = Ref(NaN)
    function advance!(sh, ps, dt; NB, injector)
        counter[] == 0 && (first[] = dot(sh.s.H, sh.Bz))
        observe!(sh, B) = trace!(book, wall, inlet, sh, B, dt / NB)
        H._step_shock!(observe!, sh, ps, dt; NB, injector)
        counter[] += 1
        if mod(counter[], setting.steps) == 0
            t = div(counter[], setting.steps)
            change = dot(sh.s.H, sh.Bz) - first[]
            inputs = (book.adv_left, book.adv_right, book.sat, book.res_left, book.res_right)
            residual = change - sum(inputs)
            @assert abs(residual) < 1e-9 && book.worst < 1e-10 && book.energy < 1e-9
            println(
                data,
                join(
                    (
                        name,
                        seed,
                        t,
                        book.stages,
                        change,
                        inputs...,
                        residual,
                        book.worst,
                        book.energy,
                    ),
                    '\t',
                ),
            )
            flush(data)
        end
        return sh
    end
    run = @timed _open_shock_reference(setting, seed; advance!)
    stats = run.value
    @assert counter[] == 20 * setting.steps && book.stages == 8 * counter[]
    for (k, x) in enumerate(_SHOCK_WINDOW)
        println(
            profiles,
            join(
                (
                    name,
                    seed,
                    x,
                    stats.speed,
                    stats.compression,
                    stats.overshoot,
                    stats.resistivity,
                    stats.profile[:, k]...,
                ),
                '\t',
            ),
        )
    end
    flush(profiles)
    println((;
        name,
        seed,
        stats.speed,
        stats.compression,
        stats.overshoot,
        stats.resistivity,
        book.res_left,
        book.res_right,
        book.energy,
        run.time,
        peakMB = Int(Sys.maxrss()) ÷ 10^6,
    ))
    flush(stdout)
end
function execute(path, seeds, treatment = nothing)
    @assert 1 <= seeds <= 4
    setting = _OPEN_SHOCK_SETTINGS.resistive
    @assert setting == (cells = (768, 1), markers = 100, births = 100, steps = 200)
    if treatment !== nothing
        @assert treatment in (:wall, :inlet) && seeds == 4
        setting = _open_shock_refinements(setting).mesh
        @assert setting == (cells = (1536, 1), markers = 200, births = 200, steps = 400)
    end
    names = treatment === nothing ? (:neither, :wall, :inlet, :both) : (treatment,)
    println((VERSION, Threads.nthreads(), BLAS.get_num_threads(), pkgdir(H), setting))
    open(path * "_ledger.tsv", "w") do data
        open(path * "_profiles.tsv", "w") do profiles
            println(
                data,
                "boundary\tseed\ttime\tstages\tchange\twall_adv\tinflow_adv\tsat\twall_res\tinflow_res\tresidual\tworst_stage\tworst_energy",
            )
            println(
                profiles,
                join(
                    (
                        "boundary",
                        "seed",
                        "x",
                        "speed",
                        "compression",
                        "overshoot",
                        "resistivity",
                        _SHOCK_PROFILE_COLUMNS...,
                    ),
                    '\t',
                ),
            )
            for seed = 1:seeds, name in names
                simulate(data, profiles, setting, name, seed)
            end
        end
    end
end
@assert length(ARGS) in (2, 3)
execute(ARGS[1], parse(Int, ARGS[2]), length(ARGS) == 3 ? Symbol(ARGS[3]) : nothing)
end
