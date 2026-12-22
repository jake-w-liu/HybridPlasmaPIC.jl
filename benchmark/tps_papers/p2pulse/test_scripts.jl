# Run on request: benchmarks.yml with the input `tps_papers`.
module TPSPulseHistoryTest
using Test
include("compare.jl")

@testset "completed snapshot time and exact size before allocation" begin
    mktempdir() do dir
        fields = zeros(ComplexF64, 12, 3)
        fields[end, :] .= 1
        path = joinpath(dir, "fields.c128")
        write(path, fields)
        meta = Dict{String,Any}(
            "complete" => true,
            "n" => 2,
            "maxwell_degree" => 0,
            "count" => 3,
            "dt" => 0.5,
            "snapshot_dt" => 1.0,
            "tmax" => 2.0,
            "field_sha256" => bytes2hex(open(sha256, path)),
        )
        save() = open(io -> TOML.print(io, meta), joinpath(dir, "run.toml"), "w")
        save()
        _, t, actual = history(dir)
        @test actual == fields && t == 0:2
        meta["tmax"] = 2.25
        save()
        @test_throws "time grid" history(dir)
        meta["tmax"] = 2.0
        meta["n"] = 1_000_000
        save()
        @test_throws "snapshot byte count" history(dir)
    end
end
@testset "every compared DMD profile has complete finite coefficients" begin
    mktempdir() do dir
        path = joinpath(dir, "nonprincipal.c128")
        profile = ones(ComplexF64, 8, 12, 6)
        write(path, profile)
        @test read_blind_profile(path, 8, 24) == profile
        open(io -> write(io, UInt8(0)), path, "a")
        @test_throws "byte count" read_blind_profile(path, 8, 24)
        profile[end] = NaN
        write(path, profile)
        @test_throws "invalid blind DMD profile" read_blind_profile(path, 8, 24)
    end
end

end
