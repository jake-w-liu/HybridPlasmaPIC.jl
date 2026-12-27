# Usage: costs.jl SHARED_DIRECTORY POLICY PAIR SAMPLES
# Parent run first to leave a genuine v3 checkpoint and archive.
module MaterialEnergyCosts
include(joinpath(@__DIR__, "..", "..", "material_yee_walls.jl"))
using Serialization

const directory = ARGS[1]
const policy = ARGS[2]
const pair = ARGS[3]
const repetitions = ARGS[4]
const samples = parse(Int, repetitions)
const old = policy == "v3"
const interval = 1 / 16

function grazing()
    ps = ParticleSet{2,Float64}(64; q = 0, m = 1)
    vn = 0x1p-29
    ps.x[1] .= vn / 16
    ps.x[2] .= (0:63) ./ 64 .+ 0.5
    ps.v[1] .= -vn
    ps.v[2] .= nextfloat(0.75, 10)
    ps.weight .= 1
    wall_laws = (((law = :restitution, coefficient = 0.5), :specular), (:specular, :specular))
    return MaterialYeePIC(
        YeeGrid((4, 4), (2.0, 2.0)),
        ps;
        dt = 1 / 8,
        wall_laws,
        relativistic = true,
    )
end

# Direct gamma minus one, evaluated at 256 bits. Compare the stored velocities,
# independently of the method that computed the drift or contact.
function accuracy(name, state, report, c)
    c2 = BigFloat(c)^2
    energy(v, m, w) =
        BigFloat(m) * BigFloat(w) * c2 * (inv(sqrt(1 - sum(abs2, BigFloat.(v)) / c2)) - 1)
    live = big(0.0)
    for ps in state.species, i in eachindex(ps.weight)
        live += energy(map(v -> v[i], ps.v), ps.m, ps.weight[i])
    end
    metadata = Dict{Tuple{Int,UInt64},Tuple{Float64,Float64}}()
    opening = name == :grazing ? grazing() : build(RUNS[name]..., interval)
    for (s, ps) in enumerate(material_yee_snapshot(opening).species), i in eachindex(ps.weight)
        metadata[(s, ps.id[i])] = (ps.m, ps.weight[i])
    end
    if name != :grazing
        for b in births(first(RUNS[name]), interval)
            metadata[(b.population, b.id)] = (state.species[b.population].m, b.weight)
        end
    end
    largest = big(0.0)
    for e in report.events
        m, w = metadata[(e.population, e.id)]
        gain = energy(e.incoming, m, w) - energy(e.outgoing, m, w)
        largest = max(largest, abs(BigFloat(e.energy) - gain))
    end
    discrepancy = abs(BigFloat(report.kinetic_energy) - live)
    println((;
        name,
        events = length(report.events),
        absolute_kinetic_error = Float64(discrepancy),
        max_absolute_event_error = Float64(largest),
        gauss = Float64(report.gauss_error),
        material_gain = Float64(report.work.material_gain),
    ))
    if name == :grazing
        @assert length(report.events) == 64
        @assert all(e -> old ? e.energy < 0 : e.energy > 0, report.events)
    end
    if !old
        @assert largest < big(2.0)^-110
        @assert discrepancy < big(2.0)^-110
    end
end

function timed(f, name, i, operation, path = nothing)
    t = @timed f()
    size = path === nothing ? 0 : filesize(path)
    println(join(("trial", policy, pair, name, i, operation, t.time, t.bytes, t.gctime, size), ','))
    return t.value
end

function service(fresh, name)
    path(ext) = joinpath(directory, "$(name)_$(policy)_$(pair)_$(ext)")
    raw, arc = path("raw"), path("archive")
    prior(ext) = joinpath(directory, "$(name)_v3_1_$(ext)")
    for i = 0:samples
        seed = timed(fresh, name, i, :build)
        model = timed(() -> step!(seed), name, i, :step)
        d = timed(() -> material_yee_diagnostics(model), name, i, :diagnostics)
        s = timed(() -> material_yee_snapshot(model), name, i, :snapshot)
        if iszero(i)
            accuracy(name, s, d, name == :grazing ? 1.0 : LIGHT)
            first_step = prior("endpoints")
            if old && pair == "1"
                serialize(first_step, state_values(s))
            else
                @assert isequal(deserialize(first_step), state_values(s))
            end
        end
        timed(() -> save_checkpoint(raw, model), name, i, :save, raw)
        dst = fresh()
        timed(() -> load_checkpoint!(dst, raw), name, i, :load, raw)
        @assert same_run(model, dst)
        timed(() -> archive_run(arc, model; rng_seed = 13), name, i, :archive, arc)
        ab = fresh()
        timed(() -> load_archive!(ab, arc), name, i, :read_archive, arc)
        @assert same_run(model, ab)
        if !old
            file, archive = prior("raw"), prior("archive")
            restored, from_archive = fresh(), fresh()
            timed(() -> load_checkpoint!(restored, file), name, i, :migrate, file)
            timed(() -> load_archive!(from_archive, archive), name, i, :migrate_archive, archive)
            @assert same_run(model, restored) && same_run(model, from_archive)
            if iszero(i)
                @assert same_run(step!(restored), step!(model))
                @assert same_run(step!(from_archive), model)
            end
        end
        flush(stdout)
    end
    println((; name, peak_process_bytes = Sys.maxrss()))
end

@assert policy in ("v3", "v4") && samples > 0 && Threads.nthreads() == 1
@assert endswith(string(grazing().configuration.policy), policy)
mkpath(directory)
println((;
    julia = VERSION,
    cpu = Sys.CPU_NAME,
    policy,
    pair,
    samples,
    precision = precision(BigFloat),
))
println("trial,policy,pair,case,index,operation,seconds,bytes,gc_seconds,file_bytes")
service(grazing, :grazing)
for name in (:returning_relativistic, :collecting_box_relativistic)
    service(() -> build(RUNS[name]..., interval), name)
end
println("all service checks passed")
end
