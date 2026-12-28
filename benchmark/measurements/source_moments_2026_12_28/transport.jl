include("begin.jl")
function model(T, split = :coulomb_boris_coulomb; rng = Xoshiro(107), n = 4)
    g = FourierGrid((4,), (T(4),))
    ions = [ParticleSet{1,T}(n; q = T(q), m = T(m)) for (q, m) in ((1, 1), (2, 4))]
    for (a, p) in enumerate(ions), j in eachindex(p.weight)
        p.x[1][j] = T(j - 0.5) * T(4 / n)
        p.weight[j] = T(4 / n)
        p.v[2][j] = T(a == 1 ? 0.125 : -0.0625)
        p.v[1][j] = T(a == 1 ? 0.0625 : -0.03125)
    end
    inner = HybridStepper(g, HybridModel(TransportElectrons(T(5 / 3)); nfloor = 0.1), CIC(), 2n)
    fill!(inner.fields.B[1], T(1))
    fill!(inner.fields.pe, T(0.25))
    st = CollisionalHybridStepper(
        inner,
        ions;
        dt = T(1 / 64),
        rng,
        coulomb_log = T(0.25),
        epsilon0 = T(1),
        weight_to_number = T(1),
        u_floor = T(1),
        angle_law = :exact_mean,
        split,
        variable_intervals = true,
    )
    return init!(st, ions), ions
end
function take_alias!(st, target)
    f = st.inner.fields
    cell = first(st.workspace.populations)
    if target === :field
        A = f.B[1]
    elseif target === :phase
        A = st.phase_work[1]
    elseif target === :gather
        A = st.inner.Ep[1]
    elseif target === :rng
        A = st.rng.vals
    else
        error("unknown target")
    end
    st.workspace.populations[1] = typeof(cell)(
        (A, cell.velocity[2], cell.velocity[3]),
        cell.cell,
        cell.index,
        cell.offset,
        cell.cursor,
    )
    cell
end
snapshot(st, ps) = deepcopy(H._checkpoint_state(st, ps))
function witness(T, split, target)
    rng = target === :rng ? MersenneTwister(107) : Xoshiro(107)
    st, ps = model(T, split; rng)
    ref, rs = model(T, split; rng)
    h = T(1 / 64)
    step!(ref, rs, h)
    @assert all(isone, ref.inner.fields.B[1])
    orig = snapshot(st, ps)
    cell = take_alias!(st, target)
    try
        step!(st, ps, h)
        st.workspace.populations[1] = cell
        println((;
            T,
            split,
            target,
            accepted = true,
            Bx = st.inner.fields.B[1],
            ok = isequal(snapshot(st, ps), snapshot(ref, rs)),
            sync = st.last_initial_work[1],
            RNG = st.rng == ref.rng,
        ))
    catch err
        st.workspace.populations[1] = cell
        msg = sprint(showerror, err)
        println((;
            T,
            split,
            target,
            accepted = false,
            msg,
            unchanged = try
                isequal(snapshot(st, ps), orig)
            catch
                false
            end,
        ))
    end
    flush(stdout)
end
