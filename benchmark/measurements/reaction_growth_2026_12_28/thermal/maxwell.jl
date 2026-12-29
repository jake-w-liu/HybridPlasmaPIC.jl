include("startup.jl")
# Drift cancels the separately-rounded part of a thermal sample.
# The reference uses rational arithmetic until each final component.
function datum(T, seed)
    trial = Xoshiro(seed)
    z = ntuple(_ -> randn(trial, T), 3)
    vt = T(1.5)
    u = map(x -> -(vt * x), z)
    target = map((a, b) -> T(Q(a) + Q(vt) * Q(b)), u, z)
    dist2 = sum(abs2, map(Q, target))
    iszero(dist2) && return nothing
    loss = T(dist2 / 4)
    area = T(128 / sqrt(Float64(dist2)))
    @assert all(isfinite, (loss, area)) && 0 < loss < dist2 / 2
    return (; seed, z, vt, u, target, loss, area, trial)
end
function make(T, kind, a, hit)
    g = FourierGrid((2,), (one(T),))
    ps = [ParticleSet{1,T}(1; q = -1, m = 1), ParticleSet{1,T}(1; q = 1, m = 3)]
    for (j, p) in enumerate(ps)
        p.x[1][1] = T(0.25)
        p.weight[1] = one(T)
        p.id[1] = UInt64(j)
    end
    hit || foreach(c -> (ps[1].v[c][1] = a.target[c]), 1:3)
    mass = T(256)
    thermal_energy = T(3) * mass * a.vt^2 / T(2)
    row = (inventory = T(64), velocity = a.u, thermal_energy = thermal_energy)
    spec = if kind === :bath
        (
            neutral_inventory = row.inventory,
            neutral_velocity = row.velocity,
            neutral_thermal_energy = row.thermal_energy,
        )
    else
        (neutral_cell_baths = [row, row],)
    end
    st = IonizingElectrostaticPIC(
        g,
        ps;
        spec...,
        cross_section = a.area,
        E_iz = a.loss,
        rng = Xoshiro(a.seed),
    )
    init!(st, ps)
    return st, ps
end
function check(T, kind, a, hit)
    st, ps = make(T, kind, a, hit)
    step!(st, ps, one(T))
    expected_rng = copy(a.trial)
    hit && rand(expected_rng, T)
    ok = st.last.events == hit && st.rng == expected_rng
    @show T kind a.seed hit st.last.events a.z a.u a.target st.nextid ok
    folder = joinpath(first(ARGS), last(ARGS))
    mkpath(folder)
    stem = joinpath(folder, "$T-$kind-$(a.seed)-$hit")
    save_checkpoint(stem * ".raw", st, ps)
    archive_run(stem * ".archive", st, ps; rng_seed = a.seed)
    for (load, suffix) in ((load_checkpoint!, ".raw"), (load_archive!, ".archive"))
        restored, other = make(T, kind, a, hit)
        load(restored, other, stem * suffix)
        @assert isequal(H._checkpoint_state(restored, other), H._checkpoint_state(st, ps))
    end
    flush(stdout)
    return ok
end
function checkscalar(T)
    trials = bad = 0
    for seed = 1:4096
        d = datum(T, seed)
        d === nothing && continue
        got = map((u, z) -> H._neutral_sample(u, d.vt, z), d.u, d.z)
        bad += got != d.target
        trials += 1
    end
    @show T trials bad
    @assert bad == (last(ARGS) == "old" ? trials : 0)
    flush(stdout)
end
for T in (Float32, Float64)
    checkscalar(T)
    a = first(x for x in map(seed -> datum(T, seed), 1:8) if x !== nothing)
    for kind in (:bath, :cell), hit in (true, false)
        @assert check(T, kind, a, hit) == (last(ARGS) == "new")
    end
end
@show Sys.maxrss()
