isdefined(Main, :H) || include("begin.jl")
function cold_replay(T, n)
    g = FourierGrid((5,), (T(1.25),))
    dt = T(1 / 16)
    u = (zero(T), one(T), zero(T))
    function start()
        local ps = pair(g, n; speed = 0, charge = false)
        ps[1].v[2] .= 1
        gas = (mass = 2, velocity = u, nσ = T(1 / 1024), rng = Xoshiro(42))
        local st = IonizingElectrostaticPIC(
            g,
            ps;
            neutral_inventory = 64,
            neutral_velocity = u,
            cross_section = 64,
            E_iz = 0.125,
            rng = Xoshiro(127),
            elastic_neutral = gas,
        )
        return init!(st, ps), ps
    end
    st, ps = start()
    step!(st, ps, dt)
    path = joinpath(TMP, "cold-$n-$T")
    archive_run(path * ".arc", st, ps; rng_seed = 127)
    valid = H.load_run(path * ".arc")
    original = valid.state
    @assert iszero(original.last_elastic.bath_energy)
    @assert all(iszero, original.last_elastic.bath_momentum)
    @assert all(==(one(T)), ps[1].v[2])
    # Closing all n electrons at rest and transferring exactly their original
    # kinetic energy and momentum to the prescribed gas makes the implied opening
    # the original comoving beam. The relative collision hazard is identically zero.
    record = deepcopy(original)
    record.ionization.inner.species[1].v[2] .= 0
    receipt = (bath_energy = Q(n // 2), bath_momentum = (Q(0), Q(n), Q(0)))
    record = merge(record, (last_elastic = receipt, total_elastic = receipt))
    serialize(path * ".bin", record)
    H.save_run(path * ".bad", record, valid.meta)
    step!(st, ps, dt)
    @assert st.last.events == 0
    for (reader, ext) in ((load_checkpoint!, ".bin"), (load_archive!, ".bad"))
        dst, rows = start()
        intact = deepcopy(H._checkpoint_state(dst, rows))
        try
            reader(dst, rows, path * ext)
        catch e
            @assert e isa ArgumentError
            @assert isequal(intact, H._checkpoint_state(dst, rows))
            println("Refused ", T, " ", n, " ", ext, " ", sprint(showerror, e), " unchanged")
            continue
        end
        @assert all(iszero, rows[1].v[2])
        step!(dst, rows, dt)
        @assert dst.last.events == n && st.last.events == 0
        println(
            "Accepted impossible transfer ",
            T,
            " n=",
            n,
            " ",
            ext,
            " resulting next-step births ",
            dst.last.events,
            " vs ",
            st.last.events,
        )
    end
    envcheck()
end
for T in (Float32, Float64), n in (1, 8)
    cold_replay(T, n)
end
