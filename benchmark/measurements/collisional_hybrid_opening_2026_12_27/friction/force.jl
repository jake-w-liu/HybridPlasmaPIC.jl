using HybridPlasmaPIC, Test, Random
include(joinpath(pwd(), "test/integrators/support/collisional_hybrid.jl"))
function trial(which)
    g = FourierGrid((6,), (3.0,))
    inner = hybrid(g, TransportElectrons(7 / 5), NGP(); η = 0.02, ηH = 0.001)
    species = map([(1, 1), (2, 4)]) do (q, m)
        ps = ParticleSet{1,Float64}(3; q, m)
        ps.x[1] .= (0:2) .+ (q - 1) / 2
        fill!(ps.v[1], q == 1 ? 0.05 : -0.05)
        fill!(ps.weight, 0.5)
        ps
    end
    st = CollisionalHybridStepper(
        inner,
        species;
        COULOMB...,
        TWO_SIDED...,
        dt = 0.1,
        rng = Xoshiro(5),
        coulomb_log = LOGARITHMS,
    )
    init!(st, species)
    step!(st, species, 1 / 1024; NB = 2)
    species[1].v[1][1] = 10
    w = st.transaction
    if which == :force_phase
        w.Eforce = st.phase_work
    elseif which == :recoil_particle
        w.recoil[1] = w.v
    elseif which == :particle_recoil
        w.v = inner.friction.recoil[2]
    elseif which == :force_recoil
        w.Eforce = inner.friction.recoil[1]
    end
    state() = deepcopy((
        x = map(p -> p.x, species),
        v = map(p -> p.v, species),
        recoil = inner.friction.recoil,
        force = inner.pressure_work.Eforce,
        fields = (inner.fields.B, inner.fields.E),
        rng = st.rng,
        clock = st.source_time,
    ))
    before = state()
    failed = try
        step!(st, species, 0.05; NB = 2)
        error("expected failure")
    catch e
        e isa ArgumentError || rethrow()
        sprint(showerror, e)
    end
    after = state()
    different = filter(key -> !isequal(before[key], after[key]), keys(before))
    println((; which, failed, different))
end
foreach(trial, (:clean, :force_phase, :recoil_particle, :particle_recoil, :force_recoil))
