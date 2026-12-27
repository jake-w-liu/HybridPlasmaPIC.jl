# A value just below 2floatmin(T) rounds up to the admissible boundary.
# The wrapped source and its particle mover must see the same interval.
function duration_model(source, dt)
    g = FourierGrid((3,), (3.0f0,))
    ps = [ParticleSet{1,Float32}(1; q, m = 1) for q in (-1, 1)]
    for (i, pop) in enumerate(ps)
        pop.weight[1] = 1
        pop.id[1] = i
        pop.x[1][1] = 0.5f0
    end
    collision = (; dt, rng = Xoshiro(3), coulomb_log = 0, epsilon0 = 1, weight_to_number = 1)
    model = if source == :ionization
        IonizingElectrostaticPIC(
            g,
            ps;
            rng = Xoshiro(3),
            neutral_inventory = 0,
            cross_section = 0,
            E_iz = 0.125,
        )
    elseif source == :pairs
        PairedEMPICStepper(g, ps; c = 1, pair_rate = 0, pair_capacity = 0, pair_weight = 1)
    elseif source == :collisional_es
        CollisionalElectrostaticPIC(ElectrostaticPIC(g, ps), ps; collision...)
    elseif source == :collisional_em
        CollisionalEMPICStepper(EMPIC(g, ps; c = 1), ps; collision...)
    else
        RadiatingEMPICStepper(
            EMPIC(g, ps; c = 1, relativistic = true),
            ps;
            dt,
            radiation_coefficients = (0, 0),
        )
    end
    return init!(model, ps), ps
end

@testset "Source interval before conversion, $source" for source in (
    :ionization,
    :pairs,
    :collisional_es,
    :collisional_em,
    :radiation,
)
    h = Float64(2floatmin(Float32))
    short = prevfloat(h)
    @test Float32(short) == h
    if source in (:collisional_es, :collisional_em, :radiation)
        @test_throws "before conversion" duration_model(source, short)
    end
    model, ps = duration_model(source, h)
    before = saved_state(model, ps)
    @test_throws "before conversion" step!(model, ps, short)
    @test isempty(differences(saved_state(model, ps), before))
    step!(model, ps, h)
    @test model.inner.last_dt[] == h
    control, particles = duration_model(source, h)
    step!(control, particles, Float32(h))
    @test isempty(differences(saved_state(model, ps), saved_state(control, particles)))
end
