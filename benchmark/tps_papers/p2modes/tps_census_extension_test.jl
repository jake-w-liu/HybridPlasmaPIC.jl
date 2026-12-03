using Test
include("extend_census.jl")

# Analytic and nonvanishing apart from the listed polynomial roots. ζ is
# OUTSIDE the rectangle; principal fractional powers are holomorphic here.
# EM and mirror boundary phases individually resolve before their ratio does.
function analytic_det(z)
    roots = [0.043 + 0.872im, 0.056 + 0.945im, 0.050 + 0.992im]
    ζ = 0.0505625 + 0.79865im
    table = Dict()
    for (model, counts) in (("em", (2, 1)), ("es", (2, 2)), ("mirror", (1, 1)), ("delayed", (3, 2)))
        row = Dict()
        for (sec, index) in (("boundary", 0), ("-1", 1), ("1", 2))
            det = if index == 0
                model == "em" ? (z - ζ)^0.65 : model == "mirror" ? (z - ζ)^(-0.65) : complex(1.0)
            else
                prod(z .- roots[1:counts[index]])
            end
            d = Dict("phase" => angle(det), "logabs" => log(abs(det)) + 950)
            if index > 0
                d["action_error"] = 1e-15
                d["parity_leak"] = 3e-14
            end
            row[sec] = d
        end
        table[model] = row
    end
    return table
end

function extension_test(dir)
    src = mkdir(joinpath(dir, "uniform"))
    out = joinpath(dir, "extension")
    a = count_contour(analytic_det, src)
    @test a["complete"] && a["samples"] == 240
    open(io -> TOML.print(io, a), joinpath(src, "complete.toml"), "w")
    calls = ComplexF64[]
    observed(z) = (push!(calls, z); analytic_det(z))
    b = extend_contour(observed, src, out)
    @test b["complete"]
    @test b["samples"] == 240 + length(calls)
    @test length(calls) == length(unique(calls)) > 0
    @test all(z -> minimum(abs.(z .- contour_nodes(16))) > 1e-12, calls)
    @test b["integers"]["mirror/em:-1"] == -1
    @test b["integers"]["delayed/em:1"] == 1
    @test b["maximum_phase_increment"] < π / 3
    @test_throws ErrorException extend_contour(observed, src, out)
    complete = joinpath(src, "complete.toml")
    contents = read(complete)
    rm(complete)
    @test_throws ErrorException extend_contour(observed, src, joinpath(dir, "refuse-prefix"))
    write(complete, contents)
    # A matching pair of producer receipts is not proof of a measured stopping
    # mesh. Even an earlier level's forged statistics invalidate the source.
    level = joinpath(src, "level_1.toml")
    orig = read(level)
    corrupt = TOML.parse(String(copy(orig)))
    corrupt["integers"]["em:1"] += 1
    open(io -> TOML.print(io, corrupt), level, "w")
    attempt = joinpath(dir, "refuse-forged-level")
    @test_throws "receipt disagrees" end_snapshot(src, attempt)
    @test !ispath(attempt)
    write(level, orig)
    # Fabricate success despite a nonzero eliminated boundary at every mesh.
    fake = mkdir(joinpath(dir, "fake-endpoint"))
    function with_boundary(z)
        row = analytic_det(z)
        row["es"]["boundary"]["phase"] = angle(z - (0.045 + 0.93im))
        return row
    end
    @test_throws "did not meet nested grid" count_contour(with_boundary, fake; maxlevel = 2)
    forged = replace(
        read(joinpath(fake, "level_2.toml"), String),
        "complete = false" => "complete = true",
    )
    for file in ("level_2.toml", "complete.toml")
        write(joinpath(fake, file), forged)
    end
    @test_throws "actual uniform stopping level" end_snapshot(fake, attempt)
    @test !ispath(attempt)

end

@testset "tps_census_genuine_triadic_extension" begin
    if !isempty(ARGS) && abspath(PROGRAM_FILE) == @__FILE__
        extension_test(mkdir(only(ARGS)))
    else
        mktempdir(extension_test)
    end
end
