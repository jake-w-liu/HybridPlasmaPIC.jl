# Run "write v1 DIRECTORY" with v1, then "read v1 DIRECTORY" with v3.
# Repeat with v2 in a separate directory.
using HybridPlasmaPIC, Random, Serialization
include(joinpath(pwd(), "test", "support", "TestSupport.jl"))
using .TestSupport: contents, differences, saved_state

function tracer()
    op = MixedShockOperators((5, 1), (4.0, 1.0))
    ps = ParticleSet{2,Float64}(10)
    ps.x[1] .= repeat(0:4, 2)
    ps.weight .= repeat([0.5, 1, 1, 1, 0.5], 2) .* repeat([7, 18], inner = 5)
    ps.v[2] .= repeat([1, 0], inner = 5)
    tracer = ParticleSet{2,Float64}(0; q = 11, m = 11)
    ions = [assign_global_particle_ids!(ps), assign_global_particle_ids!(tracer; species = 1)]
    closed = OpenHallReservoir(1.0, -1.0, 0.0)
    st = OpenHallHybrid(
        op,
        HybridModel(IsothermalElectrons(1.0); η = 1 / 4),
        ions,
        [(closed, closed) for _ in ions];
        rng = Xoshiro(5),
        B = ntuple(_ -> zeros(op.n), 3),
        max_levels = 4,
        max_births = 0,
        max_particles = 16,
        max_draws = 0,
    )
    init!(st, ions)
    return st, ions
end

function paired()
    op = MixedShockOperators((5, 1), (4.0, 1.0))
    ions = [ParticleSet{2,Float64}(5; q, m = q^2) for q in (1, 2)]
    for (s, ps) in enumerate(ions)
        ps.x[1] .= [1 / 8, 1, 2, 3, 31 / 8]
        ps.weight .= [0.5, 1, 1, 1, 0.5] .* (s == 1 ? 1.0 : 0.25 + eps())
        fill!(ps.v[2], 0.75)
        assign_global_particle_ids!(ps; species = s - 1)
    end
    closed = OpenHallReservoir(1.0, -1.0, 0.0)
    st = OpenHallHybrid(
        op,
        HybridModel(IsothermalElectrons(0.0); η = 1 / 4),
        ions,
        [(closed, closed) for _ in ions];
        rng = Xoshiro(5),
        B = ntuple(_ -> zeros(op.n), 3),
        max_levels = 4,
        max_births = 0,
        max_particles = 16,
        max_draws = 0,
    )
    init!(st, ions)
    return st, ions
end
function write_legacy(dir)
    st, rows = problem()
    for t = 0:1
        t == 1 && step!(st, rows, 1 / 128)
        path = joinpath(dir, "old$t.chk")
        save_checkpoint(path, st, rows)
        archive_run(joinpath(dir, "old$t.run"), st, rows; rng_seed = 5)
        record = deserialize(path)
        @assert record.configuration.friction_policy === old_policy
        println((; t, y = record.fields.E[2]))
    end
end

function read_legacy(dir)
    for t = 0:1, (load!, format) in ((load_checkpoint!, "chk"), (load_archive!, "run"))
        old = deserialize(joinpath(dir, "old$t.chk"))
        st, rows = problem()
        load!(st, rows, joinpath(dir, "old$t.$format"))
        @assert old.configuration.friction_policy === old_policy
        t == 0 && @assert old.fields.E != st.fields.E
        if t == 0
            @assert old.fields.E[2][3] == opening
            @assert iszero(st.fields.E[2][3])
        end
        config = merge(old.configuration, (friction_policy = :charge_square_species_drag_v3,))
        fields = merge(old.fields, (E = st.fields.E,))
        expected = merge(old, (; configuration = config, fields))
        y = copy(st.fields.E[2])
        mktempdir() do scratch
            check = joinpath(scratch, "check.chk")
            save_checkpoint(check, st, rows)
            @assert isempty(differences(contents(expected), contents(deserialize(check))))
            path = joinpath(scratch, "new.$format")
            if format == "chk"
                save_checkpoint(path, st, rows)
            else
                archive_run(path, st, rows; rng_seed = 5)
            end
            twin, ions = problem()
            load!(twin, ions, path)
            @assert isempty(differences(saved_state(st, rows), saved_state(twin, ions)))
            step!(st, rows, 1 / 128)
            step!(twin, ions, 1 / 128)
            @assert isempty(differences(saved_state(st, rows), saved_state(twin, ions)))
        end
        println((; t, format, y, repeated_step = st.step[]))
    end
end

mode, version, dir = ARGS
@assert version in ("v1", "v2")
const problem = version == "v1" ? tracer : paired
const old_policy = Symbol("charge_square_species_drag_", version)
const opening = version == "v1" ? -2.0^-52 : -2.0^-54
println((; VERSION, threads = Threads.nthreads(), mode, version))
@assert mode in ("write", "read")
mode == "write" ? write_legacy(mkpath(dir)) : read_legacy(dir)
println((peak_bytes = Sys.maxrss(),))
