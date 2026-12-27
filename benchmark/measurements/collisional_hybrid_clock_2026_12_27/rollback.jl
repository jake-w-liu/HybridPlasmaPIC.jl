module AliasProbe
using HybridPlasmaPIC, Random
const H = HybridPlasmaPIC
function sample(rng)
    g = FourierGrid((2,), (2.0,))
    p = ParticleSet{1,Float64}(4; q = 1.0, m = 1.0)
    p.x[1] .= [0.25, 0.50, 1.25, 1.50]
    p.v[2] .= [1.0, -1.0, 1.0, -1.0]
    fill!(p.weight, 0.5)
    P = [p]
    inner = HybridStepper(g, HybridModel(IsothermalElectrons(0.1)), CIC(), 0)
    fill!(inner.fields.B[1], 1.0)
    s = CollisionalHybridStepper(
        inner,
        P;
        dt = 0.1,
        rng,
        coulomb_log = 1.0,
        epsilon0 = 1.0,
        weight_to_number = 1.0,
        u_floor = 1.0,
        variable_intervals = true,
        split = :coulomb_boris_coulomb,
    )
    init!(s, P)
    p.v[3][3:4] .= 0.6floatmax() .* (1, -1)
    beginrng = copy(s.rng)
    before = deepcopy(P[1].v)
    # Reproduce a damaged private rollback stream. Ensure no draw survives a failure.
    s.transaction.rng = s.rng
    try
        step!(s, P, 0.1)
        error("Expected rejection")
    catch e
        e isa ArgumentError || rethrow()
        println((;
            alg = typeof(rng),
            failure = sprint(showerror, e),
            changed = s.rng != beginrng,
            t = s.source_time,
            preserved = P[1].v == before,
        ))
    end
end
sample(Xoshiro(2))
sample(MersenneTwister(2))
end
