include("pressure.jl")

@testset "The matching pressure may occupy a different column" begin
    data = setup(HALVES...)
    cfg = (; data..., launch = (; data.launch..., s = 0.62, sigma_span = 1e-5))
    function make(labels, ionlabels, quiet)
        shared = (; SURFACE..., blend_span = (0.1, 0.5))
        electron = electrons(cfg; feedback = (; shared..., flux_surfaces = labels))
        ion = ions(
            cfg;
            feedback = (; shared..., flux_surfaces = ionlabels, ion_populations = PAIRS),
            launch_energy = quiet ? 0 : 1,
        )
        pe = Float64(Q(data.base.T[1]) / ion.ray.temperature)
        particles = [beams(data, 1, 1, 0.5, pe) for _ = 1:2]
        return plasma(data, particles, pe; rf_heating = electron, ion_rf_heating = ion)
    end
    for (a, b, quiet) in
        (((0.40,), (0.38, 0.40), false), ((0.38, 0.40), (0.38,), true), ((0.38,), (0.40,), false))
        run = make(a, b, quiet)
        step!(run..., STEP)
        mktempdir() do dir
            path = joinpath(dir, "shared")
            save_checkpoint(path, run...)
            saved = deserialize(path)
            dest = make(a, b, quiet)
            load_checkpoint!(dest..., path)
            @test first(dest).step == 1
            if quiet
                @test isempty(saved.ion_rf_phase.moments)
            elseif length(b) == 2
                @test first(run).rf_heating.projection[1] == first(run).ion_rf_heating.projection[2]
                saved.ion_rf_phase.moments[1, 2] *= 11 // 10
                serialize(path, saved)
                @test_throws "opening electron pressure" load_checkpoint!(dest..., path)
            else
                @test first(run).rf_heating.projection[1] != first(run).ion_rf_heating.projection[1]
            end
            step!(dest..., STEP)
            step!(run..., STEP)
            file = joinpath(dir, "good")
            save_checkpoint(file, run...)
            s = deserialize(file)
            @test first(dest).time == s.time
            @test first(dest).beta == s.beta
            @test first(dest).fields.pe == s.fields.pe
            @test first(dest).ion_rf_phase.moments == s.ion_rf_phase.moments
        end
    end
end
