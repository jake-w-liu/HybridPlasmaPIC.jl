using HybridPlasmaPIC, Test, Random
include(joinpath(pwd(), "test/integrators/support/collisional_hybrid.jl"))
function build(coulomb)
    g = FourierGrid((4, 3), (2.0f0, 1.8f0))
    species = gas(g)
    physics = coulomb ? (; resistivity = 1e-3) : (; η = 0.02, ηH = 0.001)
    inner = hybrid(g, TransportElectrons(7 / 5), PCS(); physics...)
    st = CollisionalHybridStepper(
        inner,
        species;
        COULOMB...,
        TWO_SIDED...,
        dt = 0.01,
        rng = Xoshiro(5),
        coulomb_log = LOGARITHMS,
    )
    init!(st, species)
    step!(st, species, st.dt; NB = 2)
    return st, species
end
function trial(coulomb, case)
    st, S = build(coulomb)
    inner, w = st.inner, st.transaction
    f = inner.friction
    if case == :repeated
        w.recoil[1] = w.recoil[2]
    elseif case == :live
        w.recoil[1] = f.recoil[2]
    elseif case == :field
        w.recoil[1] = w.fields.B
    elseif case == :force
        w.recoil[1] = w.Eforce
    elseif case == :resist
        w.resistivity = w.fields.n
    elseif case == :vfield
        w.friction_field = w.fields.B
    elseif case == :liveforce
        w.recoil[1] = inner.pressure_work.Eforce
    elseif case == :resistlive
        w.resistivity = inner.fields.n
    end
    foreach(ps -> fill!(ps.weight, 0), S)
    state() = deepcopy((
        recoil = f.recoil,
        eta = f.resistivity,
        force = inner.pressure_work.Eforce,
        B = inner.fields.B,
        n = inner.fields.n,
        field = f.field,
        rng = st.rng,
        time = st.source_time,
    ))
    before = state()
    failed = try
        init!(st, S)
        error("expected failure")
    catch e
        e isa ArgumentError || rethrow()
        sprint(showerror, e)
    end
    after = state()
    different = filter(key -> !isequal(before[key], after[key]), keys(before))
    println((; coulomb, case, failed, different))
end
for p in (false, true)
    for c in (:clean, :repeated, :live, :field, :force, :liveforce, :vfield)
        trial(p, c)
    end
    if p
        trial(p, :resist)
        trial(p, :resistlive)
    end
end
