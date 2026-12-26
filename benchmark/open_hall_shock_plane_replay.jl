# julia --cpu-target=haswell --project=. benchmark/open_hall_shock_plane_replay.jl
# Replay the reduction of the fifteen measured profiles, without advancing
# particles. The three digests are those of job 160588819837 on Julia 1.13.5.
# Use the tested x86 target for byte comparison, including the last digits
# of the profile norms. Native targets can give different final digits.
using SHA
include(joinpath(@__DIR__, "..", "validation", "45_open_hall_shock_plane", "ensemble.jl"))

function replay_plane_shock()
    revision = "518422b8d014780d34eae543e6329fbf7d573cb1"
    id = VALIDATION_CASE.id
    source = joinpath(@__DIR__, "..", "validation", id, "run_51913376500")
    measure(plan) = _plane_collect(source, plan, revision)
    output = mktempdir(mkpath("results"); prefix = "plane-51913376500-", cleanup = false)
    println((; revision, julia = VERSION, output))
    checks = case_45_open_hall_shock_plane(output; measure)
    _print_results(checks)
    all(row -> row.status == "pass", checks) || error("plane shock limit exceeded")
    for (suffix, digest) in (
        "" => "450f56cf30eb5a550bf25acdf286aae638a2b52a416f7dedbd0df07a96dc2ee5",
        "_profiles" => "d301621e55a10d872d9f2760c1791d9805b3bb87da33c066c37189ab48369b6f",
        "_scalars" => "ffce892f4a7fd81e8e24b9e3453d39662fbde39e6f50fbb989a86b9bc283ec3d",
    )
        file = "$id$suffix.csv"
        actual = bytes2hex(sha256(read(joinpath(output, file))))
        actual == digest || error(
            "$file differs from job 160588819837 (SHA-256 $actual). " *
            "For byte replay use Julia 1.13.5 with --cpu-target=haswell.",
        )
        println("$file matches job 160588819837")
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) || error("usage: julia --project=. benchmark/open_hall_shock_plane_replay.jl")
    replay_plane_shock()
end
