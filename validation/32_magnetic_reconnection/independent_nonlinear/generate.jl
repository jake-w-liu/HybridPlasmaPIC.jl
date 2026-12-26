#!/usr/bin/env julia

# Generate the shared initial conditions and the four Julia endpoint states.
# compare.py evolves its own copy from the initial particle and magnetic data.
using HybridPlasmaPIC

function snapshot(particles, fields)
    arrays = (particles.x..., particles.v..., particles.weight, fields.B..., fields.E..., fields.n)
    data = vcat(map(vec, arrays)...)
    all(isfinite, data) || error("nonfinite sample")
    return htol.(reinterpret(UInt64, data))
end

function generate(directory, seed)
    grid = FourierGrid((16, 32), (12.8, 12.8))
    model = HybridModel(IsothermalElectrons(0.25); ηH = 1e-3, η = 0.0, de2 = 0.0)
    count = 8 * prod(grid.n)
    first_sample = nothing
    for steps in (40, 80, 160, 320)
        state = HybridStepper(grid, model, PCS(), count)
        particles = ParticleSet{2,Float64}(count)
        HybridPlasmaPIC._harris_sheet!(
            particles,
            state.fields.B,
            grid.L;
            sheet = true,
            λ = 0.5,
            B0 = 1.0,
            Ti = 0.25,
            Te = 0.25,
            n_b = 0.2,
            δ = 0.1,
            seed,
        )
        init!(state, particles)
        sample = snapshot(particles, state.fields)
        if isnothing(first_sample)
            first_sample = sample
            write(joinpath(directory, "seed_$(seed)_initial.bin"), sample)
        else
            first_sample == sample || error("initial conditions differ across refinements")
        end
        dt = 1.6 / steps
        for _ = 1:steps
            step!(state, particles, dt; NB = 8)
        end
        # The clock accumulates at most one rounding per step.
        state.step[] == steps && abs(state.time[] - 1.6) <= steps * eps(1.6) ||
            error("incomplete trajectory")
        write(joinpath(directory, "seed_$(seed)_$(steps).bin"), snapshot(particles, state.fields))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    VERSION >= v"1.13" || error("Julia 1.13 or later required")
    realpath(pkgdir(HybridPlasmaPIC)) == realpath(joinpath(@__DIR__, "..", "..", "..")) ||
        error("select a Julia project that loads this checkout")
    println("Julia ", VERSION, " using ", pathof(HybridPlasmaPIC))
    for seed in (1, 2)
        generate(only(ARGS), seed)
    end
end
