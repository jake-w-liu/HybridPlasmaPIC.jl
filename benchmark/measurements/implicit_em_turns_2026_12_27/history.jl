# Run the writer and reader in separate Julia processes, as in README.md.
using HybridPlasmaPIC, LinearAlgebra, Serialization
const H = HybridPlasmaPIC
BLAS.set_num_threads(1)
@assert Threads.nthreads() == 1

function build(T, fixed, reduced, forced)
    g = FourierGrid((5,), (T(5),))
    h = T(5 * 65536)
    ps = [ParticleSet{1,T}(5; q, m = h^2) for q in (-1, 1)]
    for p in ps
        p.x[1] .= T.(0:4) .+ 16eps(T)
        p.v[1] .= 1
        p.weight .= 1
    end
    fixed && push!(ps, ParticleSet{1,T}(1; q = 0, m = 1))
    mobile = fixed ? [true, true, false] : [true, true]
    options = reduced ? (; reduce_turns = true) : (;)
    forced && (options = (; options..., component_forcing = true))
    st = ImplicitEMPICStepper(
        g,
        CIC(),
        ps;
        c = 2,
        mobile,
        nonlinear_atol = max(T(1e-11), 128eps(T)),
        nonlinear_rtol = 0,
        options...,
    )
    fill!(st.fields.E[2], h)
    init!(st, ps)
    return st, ps, h
end

# Compare all stored scalars and arrays, including the solver report by value.
function record(state)
    r = state.last_report
    report = NamedTuple{fieldnames(typeof(r))}(ntuple(i -> getfield(r, i), fieldcount(typeof(r))))
    return merge(state, (; last_report = report))
end

function run_trial(action, directory, T, fixed, reduced, forced)
    schema = 1 + fixed + 2reduced + 4forced
    prefix = joinpath(directory, "$T-$schema")
    raw, archive, next = prefix * ".chk", prefix * ".run", prefix * "-next.chk"
    if action == "write"
        st, ps, h = build(T, fixed, reduced, forced)
        step!(st, ps, h)
        @assert st.last_report.newton_iterations > 0
        @assert ps[1].x[1][1] == (reduced ? 16eps(T) : zero(T))
        save_checkpoint(raw, st, ps)
        archive_run(archive, st, ps; rng_seed = 7)
        @assert deserialize(raw).schema == schema
        step!(st, ps, h)
        save_checkpoint(next, st, ps)
        println((; action, T, schema, iterations = st.last_report.newton_iterations))
    else
        @assert action == "replay"
        for (reader, path) in ((load_checkpoint!, raw), (load_archive!, archive))
            st, ps, h = build(T, fixed, reduced, forced)
            reader(st, ps, path)
            @assert isequal(record(H._checkpoint_state(st, ps)), record(deserialize(raw)))
            step!(st, ps, h)
            @assert isequal(record(H._checkpoint_state(st, ps)), record(deserialize(next)))
            println((; action, T, schema, format = nameof(reader), identical = true))
        end
    end
end

action, policy, directory = ARGS
@assert policy in ("default", "reduced", "capped", "capped_reduced")
action == "write" && mkpath(directory)
println((; VERSION, policy))
for T in (Float32, Float64), fixed in (false, true)
    run_trial(
        action,
        directory,
        T,
        fixed,
        endswith(policy, "reduced"),
        startswith(policy, "capped"),
    )
end
