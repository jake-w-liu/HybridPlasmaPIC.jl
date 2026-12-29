# Compare two unmodified sets of results from ../recovery/study.jl.
# Use a fresh output directory for each source pair.
include("../recovery/cases.jl")
include("../recovery/bounds.jl")
const outdir = abspath(only(ARGS))

function compare(group)
    function readrows(phase)
        path = joinpath(outdir, string(group, "-", phase, ".csv"))
        data = split.(readlines(path), ',')
        records = Dict((parse(Int, r[1]), parse(Int, r[2])) => r for r in data)
        @assert length(records) == length(data)
        println(basename(path), " ", bytes2hex(sha256(read(path))))
        return records
    end
    a, b = readrows("base"), readrows("new")
    completed(rows) = Set(k for (k, v) in rows if v[3] == "ok")
    old, new = completed(a), completed(b)
    lost, won = setdiff(old, new), sort(collect(setdiff(new, old)))
    changed = sort([k for k in intersect(old, new) if a[k] != b[k]])
    previous = sort([k for k in old if a[k][10:11] != b[k][10:11]])
    @show group length(old) length(new) lost won changed previous
    @test isempty(lost)
    @test isempty(previous)
    @test isempty(changed)
    @test all(k -> k[2] == 2, won)
    return first.(won)
end

@testset "Original stress groups and new second intervals" begin
    open(joinpath(outdir, "energyall.csv"), "w") do f
        println(
            f,
            "group,row,step,status,newton,linear,calls,backtracks,klocal,kideal,kstored,particle,raw,corrected,hlocal,hideal,hstored,kcum,kcumideal,wcum,hcum,hcumideal,vel_local,vel_ideal,field_error,reversed,missed,states,low,high,best,signed,same_states,same_low,same_high,same_best,same_signed,native,hparticle",
        )
        for group in (:main, :one, :two, :three)
            for i in compare(group)
                energy_report!(f, group, i)
            end
        end
    end
end

include("../recovery/signs.jl")
rows = split.(readlines(joinpath(outdir, "energyall.csv"))[2:end], ',')
@testset "Signed energy and resolved impulses at the newly reached steps" begin
    for r in rows
        @test r[4] == "ok"
        r[3] == "2" || continue
        val(i) = parse(Float64, r[i])
        @test sign(val(9)) == sign(val(10)) == sign(val(11)) == sign(val(12))
        @test sign(val(15)) == sign(val(16)) == sign(val(17))
        @test sign(val(18)) == sign(val(19)) == sign(val(20))
        @test sign(val(21)) == sign(val(22))
        @test max(val(23), val(24)) <= 2
        @test val(26) == val(27) == 0
        @test val(38) <= 1
    end
end
