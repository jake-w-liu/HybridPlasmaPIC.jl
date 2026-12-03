# Analytic-only cross-language binary fixture. Never a release certificate.
include("census.jl") # analytic base writer only; never the physical lane's model
include("adaptive_lane.jl")
using Test
function calibrated_fixture(z)
    a = 0.02460 + 0.90580im
    b = 0.02455 + 0.90595im
    c = 0.050 + 0.884im
    d = 0.055 + 0.960im
    out = Dict()
    for network in ("em", "es", "mirror", "delayed")
        row = Dict()
        for sector in ("boundary", "-1", "1")
            # +1002 exercises log arithmetic without overflowing exp(logabs).
            w = 1002.0 + 0im
            if sector != "boundary"
                roots = if sector == "-1"
                    network == "mirror" ? (a,) : (a, b)
                else
                    network in ("es", "delayed") ? (c, d) : (c,)
                end
                w += sum(log(z - u) for u in roots)
                # Analytic in this rectangle, with a sharp but zero-count
                # excursion on the left. Ratio and absolute phases differ.
                network == "delayed" && (w += 0.35 * log((z - complex(0.0239, 0.909)) / 0.02))
            end
            phase = angle(cis(imag(w)))
            e = Dict("phase" => phase, "logabs" => real(w))
            if sector != "boundary"
                merge!(e, Dict("action_error" => 1e-15, "parity_leak" => 1e-14))
            end
            row[sector] = e
        end
        out[network] = row
    end
    return out
end

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) == 2 && first(ARGS) == "base"
        dir = mkdir(ARGS[2])
        @test_throws "census did not meet nested grid" count_contour(
            calibrated_fixture,
            dir;
            maxlevel = 0,
        )
        @test TOML.parsefile(joinpath(dir, "level_0.toml"))["samples"] == 60
        @test !ispath(joinpath(dir, "complete.toml"))
    elseif length(ARGS) == 3 && first(ARGS) == "lane"
        adaptive_lane_main(nothing, ARGS[2:end]; model_factory = (_, input) -> calibrated_fixture)
    else
        error("usage: tps_adaptive_fixture.jl base NEW_UNIFORM | lane EXPERIMENT 1|2")
    end
end
