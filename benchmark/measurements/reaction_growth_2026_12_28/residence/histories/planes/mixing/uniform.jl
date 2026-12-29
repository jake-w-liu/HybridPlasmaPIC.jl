include("trajectories.jl")
function uniform(mode, T, seed)
    g = FourierGrid((4,), (one(T),))
    species = map([(-1, 1), (1, 1836)]) do (q, m)
        ps = ParticleSet{1,T}(1; q, m)
        ps.x[1][1] = T(1 // 8)
        ps.weight[1] = T(1 // 32)
        ps.id[1] = q < 0 ? 1 : 2
        ps
    end
    row = (inventory = T(1), velocity = (one(T), zero(T), zero(T)))
    config = if mode == :cells
        (; neutral_cells = fill(row, 4), neutral_cell_transport = :ballistic_periodic)
    else
        (;
            neutral_cell_baths = fill((; row..., thermal_energy = zero(T)), 4),
            neutral_cell_bath_transport = :ballistic_moments,
        )
    end
    st = IonizingElectrostaticPIC(
        g,
        species;
        cross_section = T(0.3),
        E_iz = T(0.125),
        rng = Xoshiro(seed),
        config...,
    )
    init!(st, species)
    return st, species
end
function damaged(s)
    b = [1, 0, 2, 1]
    a = circshift(b, 1)
    if haskey(s, :cell_transport_opening)
        s.cell_transport_opening .= b
        s.cell_reservoir_phase.opening .= a
    else
        function scale!(rows, w)
            for (j, m) in enumerate(rows)
                k = w[j]
                rows[j] = (
                    mass = k * m.mass,
                    energy = k * m.energy,
                    momentum = map(u -> k * u, m.momentum),
                )
            end
        end
        scale!(s.cell_bath_transport_opening, b)
        scale!(s.cell_bath_remaining, a)
    end
    return s
end
function probe(mode, T, readold)
    draws(seed) =
        let r = Xoshiro(seed)
            [rand(r, T) for _ = 1:4]
        end
    seed = findfirst(seed -> begin
        a = draws(seed)
        minimum(a[1:3]) > 0.29 && 0.29 < a[4] < 0.44
    end, 1:1000)
    name = joinpath(ARGS[1], string("uniform-", mode, "-", T))
    original = uniform(mode, T, seed)
    dt = T(1 // 4)
    for _ = 1:3
        step!(original..., dt)
    end
    st = first(original)
    @assert st.total.events == 0
    println(
        "mode=",
        mode,
        " T=",
        T,
        " seed=",
        seed,
        " draws=",
        draws(seed),
        " p=",
        -expm1(-T(0.3)),
        " p_tampered=",
        -expm1(-T(0.6)),
    )
    expref = signature(original...)
    save_checkpoint(name * ".good.bin", original...)
    archive_run(name * ".good.arc", original...; rng_seed = seed)
    step!(original..., dt)
    @assert st.total.events == 0 && st.nextid == 3
    for (load, suffix) in ((load_checkpoint!, ".bin"), (load_archive!, ".arc"))
        model = uniform(mode, T, seed)
        load(model..., name * ".good" * suffix)
        @assert isequal(expref, signature(model...))
        step!(model..., dt)
        @assert isequal(signature(original...), signature(model...))
        println(
            "  ",
            suffix,
            " valid unchanged => step 4 births ",
            first(model).total.events,
            " nextid ",
            first(model).nextid,
        )
    end
    bad = name * ".bad"
    readold || serialize(bad * ".bin", damaged(deserialize(name * ".good.bin")))
    for (load, suffix) in ((load_checkpoint!, ".bin"), (load_archive!, ".arc"))
        model = uniform(mode, T, seed)
        pristine = signature(model...)
        if readold
            @test_throws ArgumentError load(model..., bad * suffix)
            @assert isequal(pristine, signature(model...))
            load(model..., name * ".good" * suffix)
            step!(model..., dt)
            @test isequal(signature(original...), signature(model...))
            println(
                "  ",
                suffix,
                " refused corrupted file with destination intact and exact recovery",
            )
        else
            load(model..., bad * suffix)
            if suffix == ".bin"
                archive_run(bad * ".arc", model...; rng_seed = seed)
                save_checkpoint(bad * "-resaved.bin", model...)
            end
            step!(model..., dt)
            @assert first(model).total.events == 1
            println(
                "  ",
                suffix,
                " accepted impossible history => step 4 births ",
                first(model).total.events,
                " nextid ",
                first(model).nextid,
            )
        end
    end
    flush(stdout)
end
for T in (Float64, Float32), mode in (:cells, :moments)
    @time probe(mode, T, "fixed" in ARGS)
end
