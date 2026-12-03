using Test
include("census.jl")

@testset "tps_census_orientation_and_rejection" begin
    roots = [0.038 + 0.901im, 0.057 + 0.937im]
    function observed(z; boundary_zero = false)
        out = Dict()
        for label in ("em", "es", "mirror", "delayed")
            out[label] = Dict(
                k => Dict("phase" => angle(v)) for (k, v) in (
                    ("boundary", boundary_zero ? z - roots[1] : 1.0),
                    ("-1", prod(z .- roots)),
                    ("1", z - first(roots)),
                )
            )
        end
        out
    end
    mktempdir() do dir
        c = count_contour(observed, dir)
        @test c["complete"]
        @test c["integers"]["em:-1"] == 2
        @test c["integers"]["em:1"] == 1
        @test c["integers"]["delayed:boundary"] == 0
        @test c["maximum_phase_increment"] < π / 3
    end
    mktempdir() do dir
        @test_throws ErrorException count_contour(
            z -> observed(z; boundary_zero = true),
            dir;
            maxlevel = 2,
        )
        @test !TOML.parsefile(joinpath(dir, "level_2.toml"))["complete"]
    end
end
