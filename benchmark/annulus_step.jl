# Time of whole toroidal annulus steps on two revisions, with a circular and a shaped section.
# Each observation is a fresh single-threaded process, and the revisions alternate. Both
# checkouts need the same instantiated Project.toml and Manifest.toml, which
# shared_environment.jl copies to the baseline.
#
#   julia --threads=1 --project=. benchmark/annulus_step.jl BASELINE
#
# The baseline of the recorded results is 982ed8d5, which forms every nodal field from rational
# numbers. Times are observations without a gate. Both revisions must reach the same bits, and the
# exact energy reports of their steps must agree. A last process prints a sampled profile of
# the current revision for each section.
using Profile, Serialization

const CURRENT = realpath(joinpath(@__DIR__, ".."))
const SHAPE = (elongation = 1.5, vertical_shift = 0.25, radial_shift = 0.125, triangularity = 0.25)
const SECTIONS = Dict("circular" => (;), "shaped" => SHAPE)
const CASES = [(s, T) for s in ("circular", "shaped") for T in ("Float64", "Float32")]
const CELLS = (9, 12, 8)
const ROUNDS = 2
const STEPS = 3
const CHILD = !isempty(ARGS) && ARGS[1] in ("--child", "--profile")

# The parent stays free of the package. Only children load it.
if CHILD
    using HybridPlasmaPIC
end

# Warm ions in the vacuum field between a fixed pressure reservoir and a finite bath.
function load(section, ::Type{T}) where {T}
    mesh = ToroidalAnnulusGrid(CELLS; R0 = 3, r_inner = 1 / 2, r_outer = 1, T, SECTIONS[section]...)
    ions = ParticleSet{3,T}((CELLS[1] - 1) * CELLS[2] * CELLS[3] * 8)
    load_toroidal_annulus_cold!(ions, mesh; number_density = 1, particles_per_cell = (2, 2, 2))
    foreach(c -> ions.v[c] .= cos.(c .* eachindex(ions.weight)) ./ 8, 1:3)
    pressure = [1 / 16 + cospi(2I[2] / CELLS[2]) / 64 for I in CartesianIndices(CELLS)]
    st = ToroidalAnnulusHybridPIC(
        mesh,
        [ions];
        beta0 = toroidal_annulus_vacuum_flux(mesh; strength = 1 / 2),
        pe0 = T.(pressure),
        pressure_reservoir = (
            1 / 16,
            (number_density = 1 / 2, heat_capacity = 2, initial_temperature = 1 / 8),
        ),
    )
    init!(st, st.owners)
    advance() = step!(st, st.owners, T(1) / 4096)
    advance()
    return st, advance
end

# The numbers of a report, without the types of the package.
plain(x::Union{Number,Nothing}) = x
plain(x::Tuple) = map(plain, x)
plain(x) = ntuple(k -> plain(getfield(x, k)), fieldcount(typeof(x)))

function child(section, T, path)
    st, advance = load(section, T)
    seconds = minimum(_ -> @elapsed(advance()), 1:STEPS)
    bytes = @allocated advance()
    ions = only(st.owners)
    serialize(path, (ions.x, ions.v, st.beta, values(st.fields), plain(st.last_report)))
    count = length(ions.weight)
    println("STEP ", 1e6 * seconds / count, ' ', bytes / count)
    return nothing
end

function observe(root, (section, T))
    return mktempdir() do directory
        path = joinpath(directory, "state.bin")
        command = `$(Base.julia_cmd()) --startup-file=no --threads=1 --project=$root`
        output = read(`$command $(@__FILE__) --child $section $T $path`, String)
        fields = split(only(filter(startswith("STEP "), split(output, '\n'))))
        microseconds, bytes = parse.(Float64, fields[2:3])
        return (; microseconds, bytes, state = deserialize(path))
    end
end

function compare(case, baseline)
    rows = (baseline = [], current = [])
    for round = 1:ROUNDS, revision in (isodd(round) ? keys(rows) : reverse(keys(rows)))
        push!(rows[revision], observe(revision === :baseline ? baseline : CURRENT, case))
    end
    for (revision, observed) in pairs(rows)
        us_per_ion = minimum(row -> row.microseconds, observed)
        bytes_per_ion = first(observed).bytes
        println((; section = case[1], type = case[2], revision, us_per_ion, bytes_per_ion))
    end
    flush(stdout)
    isequal(first(rows.baseline).state, first(rows.current).state) ||
        error("The revisions reach different states for $case")
    return nothing
end

function show_profile()
    for section in ("circular", "shaped")
        _, advance = load(section, Float64)
        Profile.clear()
        Profile.init(; n = 10^7, delay = 1e-3)
        start = time()
        @profile while time() - start < 5
            advance()
        end
        println("profile of $section steps")
        Profile.print(
            IOContext(stdout, :displaysize => (10_000, 200));
            format = :flat,
            sortedby = :count,
            mincount = 40,
        )
    end
    return nothing
end

if CHILD && ARGS[1] == "--profile"
    show_profile()
elseif CHILD
    length(ARGS) == 4 || error("Usage: annulus_step.jl --child SECTION TYPE STATE")
    child(ARGS[2], Dict("Float64" => Float64, "Float32" => Float32)[ARGS[3]], ARGS[4])
else
    length(ARGS) == 1 || error("Usage: annulus_step.jl BASELINE")
    foreach(case -> compare(case, realpath(ARGS[1])), CASES)
    command = `$(Base.julia_cmd()) --startup-file=no --threads=1 --project=$CURRENT`
    run(`$command $(@__FILE__) --profile`)
end
