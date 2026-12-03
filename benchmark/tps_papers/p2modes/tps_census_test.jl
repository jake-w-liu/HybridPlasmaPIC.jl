using Test
include("census.jl")

@testset "tps_census_orientation_and_rejection" begin
    roots = [0.038 + 0.901im, 0.057 + 0.937im]
    function observed(z; boundary_zero = false)
        out = Dict()
        for label in ("em", "es", "mirror", "delayed")
            out[label] = Dict(
                k => Dict("phase" => angle(v), "logabs" => log(abs(v))) for (k, v) in (
                    ("boundary", boundary_zero ? z - roots[1] : 1.0),
                    ("-1", prod(z .- roots)),
                    ("1", z - first(roots)),
                )
            )
            for s in ("-1", "1")
                merge!(out[label][s], Dict("action_error" => 0.0, "parity_leak" => 0.0))
            end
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
    mktempdir() do dir
        function negative(z)
            row = observed(z)
            row["em"]["1"]["phase"] *= -1
            return row
        end
        @test_throws "did not meet nested grid" count_contour(negative, dir; maxlevel = 2)
        r = TOML.parsefile(joinpath(dir, "level_2.toml"))
        @test r["integers"]["em:1"] == -1 && !r["complete"]
    end
    for (sec, field, bad) in
        (("boundary", "logabs", -Inf), ("-1", "action_error", 1e-9), ("1", "parity_leak", -eps()))
        mktempdir() do dir
            function corrupt(z)
                row = observed(z)
                row["mirror"][sec][field] = bad
                return row
            end
            @test_throws ErrorException count_contour(corrupt, dir)
            @test !isfile(joinpath(dir, "level_0.toml"))
        end
    end

end
