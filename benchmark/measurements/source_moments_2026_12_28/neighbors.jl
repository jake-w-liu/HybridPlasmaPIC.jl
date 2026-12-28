include("setup.jl")
function makeem(split)
    g = FourierGrid((4,), (4.0,))
    species = [ParticleSet{1,Float64}(4; q, m = 1.0) for q in (1.0, -1.0)]
    for p in species
        p.x[1] .= ((1:4) .- 0.5)
        fill!(p.v[2], p.q / 16)
        fill!(p.weight, 1.0)
    end
    inner = EMPIC(g, species; c = 1.0, shape = CIC())
    st = CollisionalEMPICStepper(
        inner,
        species;
        dt = 1 / 64,
        rng = Xoshiro(107),
        epsilon0 = 1,
        weight_to_number = 1,
        coulomb_log = [0.0 pi; pi 0.0],
        u_floor = 1.0,
        angle_law = :exact_mean,
        split,
        collision_velocity_policy = :integer_endpoint,
    )
    return init!(st, species), species
end
function neighbor(st, ps, target)
    g = st.grid
    w = first(st.workspace.populations)
    v = first(ps).v
    if target === :particle
        first(ps).v = (g.kvec[1], v[2], v[3])
    elseif target === :particle_kfull
        first(ps).v = (v[1], g.kfull[1], v[3])
    elseif target === :particle_gather
        st.inner.Ep = (v[1], st.inner.Ep[2], st.inner.Ep[3])
    elseif target === :particle_stage
        st.inner.k2 = (v[1], st.inner.k2[2], st.inner.k2[3])
    elseif target === :workspace
        velocities = (g.kfull[1], w.velocity[2], w.velocity[3])
        st.workspace.populations[1] = typeof(w)(velocities, w.cell, w.index, w.offset, w.cursor)
    elseif target === :index
        st.workspace.populations[1] = typeof(w)(w.velocity, w.cell, w.index, w.offset, g.midx[1])
    end
    state() = deepcopy((;
        x = map(p -> p.x, ps),
        v = map(p -> p.v, ps),
        k = g.kfull,
        kvec = g.kvec,
        midx = g.midx,
        phase = st.phase,
        time = st.source_time,
        rng = st.rng,
    ))
    before = state()
    err = try
        step!(st, ps, 1 / 64)
        nothing
    catch e
        sprint(showerror, e)
    end
    after = state()
    changed = [k for k in keys(before) if !isequal(before[k], after[k])]
    println((;
        kind = typeof(st).name.name,
        st.split,
        target,
        err,
        changed,
        kvec = g.kvec,
        k = g.kfull,
        midx = g.midx,
    ))
    flush(stdout)
end
for split in (:coulomb_field_coulomb, :field_then_coulomb)
    for target in (:workspace, :index, :particle, :particle_kfull)
        neighbor(makeem(split)..., target)
    end
end
for target in (:particle, :particle_kfull, :particle_stage, :particle_gather)
    neighbor(model(Float64)..., target)
end
