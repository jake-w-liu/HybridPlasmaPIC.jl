# Follow each RK stage in the two published Case 41 PerpShock runs.
module ShockFlux
import HybridPlasmaPIC as H
using LinearAlgebra
BLAS.set_num_threads(1)
H.FFTW.set_num_threads(1)
@assert Threads.nthreads() == BLAS.get_num_threads() == H.FFTW.get_num_threads() == 1

const case41 = joinpath(pkgdir(H), "validation", "41_open_hall_shock")
include(joinpath(case41, "campaign.jl"))

mutable struct Ledger
    stages::Int
    adv_left::Float64
    adv_right::Float64
    sat::Float64
    res_left::Float64
    res_right::Float64
    worst::Float64
end

function trace!(book, zero_flux, sh, field, h)
    (; s, η, τ, B0, ux) = sh
    d2 = zero_flux ? H._shock_zero_flux_diffusion!(sh, field) : H._shock_diffusion!(sh, field)
    left = zero_flux ? 0.0 : -η * (field[2] - field[1]) / s.dx
    right = zero_flux ? 0.0 : η * (field[end] - field[end-1]) / s.dx
    # The endpoint terms must account for the entire resistive flux change.
    book.worst = max(book.worst, abs(η * dot(s.H, d2) - left - right))
    factor = h * (1, 2, 2, 1)[1+mod(book.stages, 4)] / 6
    book.adv_left += factor * ux[1] * field[1]
    book.adv_right -= factor * ux[end] * field[end]
    book.sat -= factor * τ * (field[end] - B0)
    book.res_left += factor * left
    book.res_right += factor * right
    book.stages += 1
    return d2
end

function one_seed(io, name, seed)
    setting = _open_shock_refinements(_OPEN_SHOCK_SETTINGS.resistive).mesh
    zero_flux = name === :zero_flux_model
    counter = Ref(0)
    book = Ledger(0, 0, 0, 0, 0, 0, 0)
    initial = Ref(NaN)
    function advance!(sh, ps, dt; NB, injector)
        counter[] == 0 && (initial[] = dot(sh.s.H, sh.Bz))
        observe!(sh, field) = trace!(book, zero_flux, sh, field, dt / NB)
        H._step_shock!(observe!, sh, ps, dt; NB, injector)
        counter[] += 1
        if iszero(mod(counter[], setting.steps))
            t = div(counter[], setting.steps)
            change = dot(sh.s.H, sh.Bz) - initial[]
            inputs = (book.adv_left, book.adv_right, book.sat, book.res_left, book.res_right)
            error = change - sum(inputs)
            @assert abs(error) < 1.0e-9 && book.worst < 1.0e-10
            println(
                io,
                join((name, seed, t, book.stages, change, inputs..., error, book.worst), '\t'),
            )
            flush(io)
        end
        return sh
    end
    result = _open_shock_reference(setting, seed; advance!)
    @assert counter[] == 8000 && book.stages == 64000
    stats = Base.structdiff(result, (; profile = 0))
    line = "resistive $name seed=$seed $stats"
    published = readlines(joinpath(case41, "run_51974675496", "seeds.txt"))
    println(line)
    println((; exact = line in published, book, peak = Sys.maxrss()))
    flush(stdout)
    return line in published
end

function run(path)
    checks = Bool[]
    open(path, "w") do io
        println(
            io,
            "boundary\tseed\ttime\tstages\tchange\twall_adv\tinflow_adv\tsat\twall_res\tinflow_res\tresidual\tworst_stage",
        )
        for name in (:separate_model, :zero_flux_model)
            push!(checks, one_seed(io, name, 1))
        end
    end
    @assert all(checks)
end
if abspath(PROGRAM_FILE) == @__FILE__
    run(only(ARGS))
end
end
