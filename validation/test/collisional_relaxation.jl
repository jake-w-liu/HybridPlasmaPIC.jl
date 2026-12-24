module CollisionalRelaxationTests
using Test
include(joinpath(@__DIR__, "..", "47_collisional_relaxation", "run.jl"))

@testset "The kinetic reference agrees with a separate program" begin
    # A Python program with another speed grid for each species gave these values, extrapolated
    # to a perfect grid.
    times = 0:10:40
    reference = _relaxation_reference(_RELAX_HEAT, times)
    known = (
        proton_temperature = [0.3, 0.390931, 0.436413, 0.462318, 0.477971],
        helium_temperature = [1.2, 0.749483, 0.590719, 0.531110, 0.509437],
        proton_shape = [1, 0.960961, 0.971027, 0.981627, 0.989043],
        helium_shape = [1, 1.155778, 1.110843, 1.049140, 1.018040],
        electron_temperature = [0.6, 0.572307, 0.551798, 0.537035, 0.526681],
    )
    for name in keys(known)
        @test reference[name] ≈ known[name] rtol = 1e-3
    end
    (; n) = _RELAX_IONS
    energy =
        n[1] .* reference.proton_temperature .+ n[2] .* reference.helium_temperature .+
        reference.electron_temperature
    @test energy ≈ fill(n[1] * 0.3 + n[2] * 1.2 + 0.6, 5) rtol = 1e-3
end

@testset "Maxwellian plasmas start with the rates of Spitzer" begin
    # The temperature of species a approaches that of b at the rate
    # (8√(2π)/3) (q_a q_b/(4πε₀))² n_b log(Λ)/(m_a m_b (T_a/m_a + T_b/m_b)^(3/2)).
    (; temperatures, electron_temperature, electron_mass, logarithm, epsilon0) = _RELAX_HEAT
    n, q, m = (_RELAX_IONS.n..., 1), (_RELAX_IONS.q..., 1), (_RELAX_IONS.m..., electron_mass)
    T, short = (temperatures..., electron_temperature), 0.0:0.01:0.01
    reference = _relaxation_reference(_RELAX_HEAT, short)
    names = (:proton_temperature, :helium_temperature, :electron_temperature)
    for (a, name) in enumerate(names)
        change = sum(setdiff(1:3, a)) do b
            speed = T[a] / m[a] + T[b] / m[b]
            strength = (q[a] * q[b] / (4π * epsilon0))^2 * n[b] * logarithm
            8sqrt(2π) / 3 * strength / (m[a] * m[b] * speed^1.5) * (T[b] - T[a])
        end
        @test (reference[name][2] - reference[name][1]) / 0.01 ≈ change rtol = 1e-2
    end
end

@testset "The reference of the drifts agrees with a separate program" begin
    # SciPy solved the same equations with a relative tolerance of 1e-11.
    reference = _relaxation_reference(_RELAX_DRIFT, 0:20:40)
    known = (
        proton_drift = [-0.2, -0.0533050, 0.0062699],
        helium_drift = [0.6, 0.3066099, 0.1874602],
        proton_temperature = [0.3, 0.2780594, 0.2879995],
        helium_temperature = [0.6, 0.3464084, 0.3071757],
        electron_temperature = [0.2, 0.2882859, 0.2928535],
    )
    for name in keys(known)
        @test reference[name] ≈ known[name] atol = 1e-7
    end
end

@testset "The case compares and writes both kinds of runs" begin
    small = (; cells = 4, protons_per_cell = 256)
    runs = (heat = (; _RELAX_HEAT..., small...), drift = (; _RELAX_DRIFT..., small...))
    for setting in runs
        ions = _relaxing_ions(setting, FourierGrid((4,), (4.0,)))
        @test sum(ions[1].weight) / 4 ≈ 0.8 && sum(ions[2].weight) / 4 ≈ 0.1
        @test allequal([ions[1].weight; ions[2].weight])
        for (ps, drift, temperature) in zip(ions, setting.drifts, setting.temperatures)
            moments = _velocity_moments(ps)
            @test collect(moments[1]) ≈ [drift, 0, 0] atol = 1e-14
            @test moments[2] ≈ temperature rtol = 1e-12
        end
    end
    mktempdir() do directory
        results = case_47_collisional_relaxation(directory; runs, times = 0:0.1:0.2)
        conserved = filter(r -> occursin(r"_(energy|momentum)$", r.metric), results)
        @test length(conserved) == 4 && all(r -> r.status == "pass", conserved)
        # The rows of the two wrong models, and seven for each run.
        @test length(results) == 16
        files = "47_collisional_relaxation" .* [".csv", "_drift.csv", "_heat.csv"]
        @test sort(readdir(directory)) == files
        lines = readlines(joinpath(directory, files[3]))
        @test length(lines) == 4 && startswith(lines[1], "time,proton_drift,helium_drift")
    end
end
end
