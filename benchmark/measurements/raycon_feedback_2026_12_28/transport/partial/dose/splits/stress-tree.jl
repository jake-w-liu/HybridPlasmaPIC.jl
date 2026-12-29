using Test
function memory(logp, x, offset)
    dep = hcat(offset, x)
    Revision._tah_ray_unlogged_remainder((; dep), 1, 2, logp)
end
@testset "Independent high precision transported powers" begin
    accepted = denied = 0
    for logp in [
            -745.1,
            -745.0,
            -743.0,
            -739.0,
            -728.0,
            -717.0,
            -709.0,
            -690.0,
            -123.0,
            -43.0,
            -0.071,
            -eps(),
            -0.0,
            eps(),
            0.0191,
            1.0,
            2.0,
            80.0,
            212.0,
            709.0,
            709.8,
            710.0,
            711.0,
        ],
        n in [1, 2, 3, 7, 32],
        z in [0, 2.0^-44, 2.0^-22, 1 / 32, 1 / 3, 1 / 2, 0.9, 1.0 - 1e-13, 1, 1.01, 1.25, 2],
        base in [0.0, 1 / 16, 2.0^14]

        raw = exp(BigFloat(logp))
        offset = Float64(base * raw / n)
        final = Float64(BigFloat(offset) + z * raw / n)
        isfinite(final) || continue
        if z <= 1
            allowance = memory(logp, fill(final, n), fill(offset, n))
            @test allowance <= logp
            direct = BigFloat(logp) + log1p(-BigFloat(z))
            if !isone(z) && BigFloat(allowance) < log(raw * (1 - BigFloat(z)))
                @show logp n z base allowance direct
            end
            @test BigFloat(allowance) >= direct
            accepted += 1
        elseif n * (BigFloat(final) - BigFloat(offset) - 64eps(final)) > 1.000001 * raw
            @test_throws "inherited split power" memory(logp, fill(final, n), fill(offset, n))
            denied += 1
        end
    end
    for logp in (-2500.0, -1470.0, -746.0)
        @test memory(logp, [0.0], [0.0]) == logp
        @test_throws "inherited split power" memory(logp, [nextfloat(0.0)], [0.0])
        @test_throws "inherited split power" memory(logp, [1e-12], [0.0])
    end
    @test memory(Inf, [1e300], [0.0]) == Inf
    @test memory(710.0, [1e308, 1e308], zeros(2)) <= 710.0
    @test_throws "inherited split power" memory(710.0, [1.2e308, 1.2e308], zeros(2))
    @show accepted denied Sys.maxrss()
end
function historical(setting...)
    Base.ScopedValues.with(setting...) do
        result = R.trace_rays(
            units,
            p;
            s = 0.4,
            theta = 0.001,
            kr = -31.5di,
            kz = 0.0,
            amplitude = true,
            sigma_span = 0.02,
            max_conversions = 1,
        )
        old = collect(Control._tah_ray_absorption_paths(result, 3))
        @test collect(Revision._tah_ray_absorption_paths(result, 3)) == old
        @test result.amplitude == old
        println((;
            history = map(first, setting),
            rays = length(result.rays),
            total = sum(w -> sum(w.dep[:, end]), old),
            rss = Int(Sys.maxrss()),
        ))
    end
end
@testset "Old ray policies preserve the complete logged trace" begin
    for item in (
        R._legacy_split_replay,
        R._rounded_monitor_replay,
        R._legacy_monitor_replay,
        R._legacy_midplane_replay,
        R._legacy_saddle_replay,
        R._legacy_transmission_replay,
        R._legacy_branch_replay,
        R._legacy_launch_replay,
    )
        historical(item => true)
    end
    for item in (R._legacy_power_replay, R._legacy_maslov_replay, R._legacy_stix_replay)
        historical(R._legacy_launch_replay => true, item => true)
    end
end
@show Sys.maxrss()
