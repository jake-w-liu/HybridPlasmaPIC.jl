# Run on request: benchmarks.yml with the input `tps_papers`.
module UniformCensusTests
include("tps_census_test.jl")
end

module TriadicExtensionTests
include("tps_census_extension_test.jl")
end

module TPSContourSourceTest
using Test
include("adaptive_lane.jl")

@testset "physical contour refuses unbound code before execution" begin
    mktempdir() do root
        @test_throws "physical model inventory" load_contour_model(root)
        src = mkdir(joinpath(root, "model-source"))
        @test_throws "physical model inventory" load_contour_model(root)
        sentinel = joinpath(root, "must-not-run")
        pins = TOML.parsefile(joinpath(@__DIR__, "adaptive-source.toml"))["source_sha256"]
        for file in keys(pins)
            write(joinpath(src, file), "touch($(repr(sentinel)))\n")
        end
        @test_throws "different physical implementation" load_contour_model(root)
        @test !ispath(sentinel)
        write(joinpath(src, "unlisted.jl"), "")
        @test_throws "physical model inventory" load_contour_model(root)
        @test !ispath(joinpath(root, "lane_1"))
    end
end
end

module TPSArchivedContourTest
using Test
include("conditional_checks.jl")

@testset "zero ratio winding is not evidence of all accepted archive samples" begin
    mktempdir() do dir
        corners = (0.024 + 0.80im, 0.075 + 0.80im, 0.075 + 1.05im, 0.024 + 1.05im)
        for n in (76, 77)
            a = ones(ComplexF64, 7, n)
            # One CCW lap with finite constant quotient phasors and maximum arc zero.
            counts = (10, 20, 10, n - 40)
            a[1, :] = [
                corners[i] + (corners[mod1(i + 1, 4)] - corners[i]) * (j / counts[i]) for
                i = 1:4 for j = 0:counts[i]-1
            ]
            @test winding(a).counts == zeros(Int, 6)
            open(io -> put_matrix(io, a), joinpath(dir, "ratio_phases.bin"), "w")
            @test_throws ErrorException archived_winding(dir, "ratio")
        end
    end
end
end

module TPSContourCoordinatorTest
using Test
using ..TPSContourSourceTest: adaptive_bytes
include("adaptive_coordinator.jl")

@testset "coordinator counts only witnessed, physically valid measurements" begin
    row = Dict(
        m => Dict(s => Dict("phase" => 0.0, "logabs" => -900.0) for s in ("boundary", "-1", "1")) for m in ("em", "es", "mirror", "delayed")
    )
    for d in values(row), s in ("-1", "1")
        merge!(d[s], Dict("action_error" => 0.0, "parity_leak" => 0.0))
    end
    mktempdir() do dir
        base = mkdir(joinpath(dir, "base"))
        function save(i)
            z = coord_z((i - 1) * AQ)
            raw = sprint(
                io ->
                    TOML.print(io, Dict("lambda" => [real(z), imag(z)], "determinants" => row)),
            )
            write(joinpath(base, "node_$i.toml"), raw)
            return "$i\t$(bytes2hex(sha256(raw)))\n"
        end
        ledger = save.(1:60)
        file = joinpath(base, "node-sha256.tsv")
        write(file, join(ledger))
        rep = census_level(fill(row, 60), 0, nothing)
        open(io -> TOML.print(io, rep), joinpath(base, "level_0.toml"), "w")
        @test length(coord_base(base)) == 60
        t = AQ ÷ 3
        bytes = adaptive_bytes(t, coord_z(t), row)
        sample = joinpath(dir, "point.bin")
        write(sample, bytes)
        receipt = "$t\t$(bytes2hex(sha256(bytes)))"
        @test coord_binary(sample, t, receipt) == coord_cols(row)
        @test_throws "unwitnessed adaptive binary" coord_binary(sample, t, "")
        row["es"]["-1"]["action_error"] = NaN
        ledger[1] = save(1)
        @test_throws "unwitnessed adaptive base" coord_base(base)
        write(file, join(ledger))
        @test_throws "invalid native determinant" coord_base(base)
    end
end
end
