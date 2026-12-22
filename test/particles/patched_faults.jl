# List the lines of the patched sources that the tests of the particles do not run, and seed faults
# in the lines that they run.
include("support/patched_copy.jl")

const PARTS = ("1", "2", "3", "4", "bounds", "dead", "tests")
const SOURCES = [
    "src/particles/boris",
    "src/particles/kinematics_range",
    "src/particles/loading",
    "src/particles/migration",
    "src/particles/particle_set",
    "src/particles/radiation_reaction",
    "src/particles/relativistic",
    "src/particles/sorting",
    "src/boundaries/particle_reservoir",
    "src/boundaries/periodic",
    "src/boundaries/reflecting_wall",
]
const KICKS = ["src/particles/boris", "src/particles/kinematics", "src/particles/relativistic"]
const PUSHES = ["particles/boris", "particles/kinematics", "particles/relativistic"]
const OTHERS = [
    "particles/loading",
    "particles/migration",
    "particles/particle_set",
    "particles/radiation_reaction",
    "particles/sorting",
    "boundaries/particle_reservoir",
    "boundaries/periodic",
    "boundaries/reflecting_wall",
]
const COPY, julia = patched_copy([map(k -> "particles_$k.patch", PARTS)...])
const FOLDER, RUNTESTS = mktempdir(), joinpath(COPY, "test", "runtests.jl")
tracing(name) = ["--code-coverage=$(joinpath(FOLDER, name)).info", "--code-coverage=@$COPY"]

function list_gaps(files)
    traces, report = mkdir(joinpath(FOLDER, "traces")), joinpath(FOLDER, "report")
    @test success(run(julia([tracing("traces/all"); RUNTESTS; files])))
    @test success(run(julia([joinpath(COPY, "tools", "coverage_report.jl"), traces, report])))
    for name in ("functions.tsv", "lines.tsv"), row in eachline(joinpath(report, name))
        any(source -> occursin("\t$source", row), SOURCES) && println("[gap] $row")
    end
end

# Three processes share the faults. A fault can end Julia. Then its process starts again, as long as
# another fault was tried.
function seed_faults(count, sources, files)
    completed = fill(false, 3)
    @sync for share = 1:3
        @async begin
            record, before = tempname(), ""
            command = julia(
                [tracing("faults-$share"); RUNTESTS; files],
                "HPIC_SEEDED_FAULTS" => "0 $count $(join(sources, ' '))",
                "HPIC_SEEDED_FAULT_SHARE" => "$share 3",
                "HPIC_LAST_SEEDED_FAULT" => record,
            )
            while !completed[share]
                process, other = open(command), String[]
                for line in eachline(process)
                    startswith(line, "[fault]") ? println(line) : push!(other, line)
                end
                completed[share] = success(process)
                now = isfile(record) ? read(record, String) : ""
                if !completed[share] && now == before
                    foreach(println, last(other, 100))
                    break
                end
                before = now
            end
        end
    end
    @test all(completed)
end

list_gaps([PUSHES; OTHERS])
seed_faults(90, KICKS, PUSHES)
seed_faults(60, ["src/particles/radiation_reaction"], ["particles/radiation_reaction"])
