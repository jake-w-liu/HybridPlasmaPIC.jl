# One occupied Fourier mode, unit box, four nodes. The initial charge
# -4cos(2πx) produces E = -2sin(2πx)/π. Both seeds start at field zeros.
using HybridPlasmaPIC, Random, Serialization

function plasma(T)
    g = FourierGrid((4,), (one(T),))
    e = ParticleSet{1,T}(1; q = -1, m = 1)
    i = ParticleSet{1,T}(1; q = 1, m = 4)
    e.id[1], i.id[1] = 1, 2
    e.x[1][1], i.x[1][1] = 0, 1 / 2
    e.v[1][1], i.v[1][1] = 1, -1
    e.weight[1] = i.weight[1] = 1
    species = [e, i]
    st = IonizingElectrostaticPIC(
        g,
        species;
        shape = CIC(),
        neutral_inventory = 1,
        cross_section = 2^20,
        E_iz = 1 / 8,
        rng = Xoshiro(1),
    )
    return init!(st, species), species
end

function check_charged(T, prior, path)
    st, ps = plasma(T)
    h = T(1 / 8)
    limit = 64eps(T)
    amplitude = 1 / π
    wave = [0, -amplitude, 0, amplitude]
    @assert st.inner.ne == [4, 0, -4, 0]
    @assert maximum(abs, st.inner.E[1] - 2wave) <= limit
    step!(st, ps, h)
    @assert (st.last.events, ps[1].id, ps[2].id) == (1, [1, 3], [2, 4])
    # The seeds now sit at 1/8 and 3/8. CIC halves the charge amplitude.
    # The newborns add zero charge and sample E = -1/(2π) at 1/8.
    @assert st.inner.ne == [2, 0, -2, 0]
    field_error = maximum(abs, st.inner.E[1] - wave)
    @assert field_error <= limit
    half = [-amplitude / 32, amplitude / 128]
    born = [p.v[1][2] for p in ps]
    @assert maximum(abs, born - half) <= limit
    save_checkpoint(path, st, ps)
    archive_run(path * ".archive", st, ps; rng_seed = 1)
    # Swap nodes 3 and 4. This preserves the mean, energy and the field
    # sampled by both newborns, but changes the old ion's next kick.
    altered = deserialize(path)
    reverse!(altered.inner.E[1], 3, 4)
    serialize(path * ".changed", altered)
    changed = plasma(T)
    refused = try
        load_checkpoint!(changed..., path * ".changed")
        false
    catch err
        err isa ArgumentError && occursin("Poisson replay", err.msg) || rethrow()
        true
    end
    @assert refused == !prior
    if prior
        step!(changed..., h)
        @assert changed[2][2].v[1][1] == -1
    end
    error = 0.0
    for (restore!, file) in ((load_checkpoint!, path), (load_archive!, path * ".archive"))
        run = plasma(T)
        restore!(run..., file)
        step!(run..., h)
        after = [p.v[1][2] for p in run[2]]
        ion = run[2][2].v[1][1]
        error = max(error, maximum(abs, after + half), abs(ion - (-1 - amplitude / 64)))
    end
    @assert error <= limit
    println((; T, prior, field_error, kick_error = error, limit, refused))
end

@assert only(ARGS) in ("prior", "current")
mktempdir() do directory
    for T in (Float32, Float64)
        check_charged(T, only(ARGS) == "prior", joinpath(directory, string(T)))
    end
end
