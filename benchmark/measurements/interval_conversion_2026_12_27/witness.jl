using HybridPlasmaPIC, Random, Test
println((; julia = VERSION, cpu = Sys.CPU_NAME))
@assert only(ARGS) in ("baseline", "fixed")
const BASELINE = only(ARGS) == "baseline"

function outcome(f, h)
    try
        f(h)
    catch err
        err isa ArgumentError || rethrow()
        message = sprint(showerror, err)
        (occursin("before conversion", message) || occursin("nonzero dt must survive", message)) ||
            rethrow()
        return :rejected
    end
    return :accepted
end

function record(T, label, f, h)
    observed = outcome(f, h)
    println((; T, label, h, stored = T(h), observed))
    @test observed === (BASELINE ? :accepted : :rejected)
    @test outcome(f, -0.0) === :accepted
end

@testset "Zero-length shortcuts $T" for T in (Float32, Float64)
    g = FourierGrid((3,), (T(3),))
    z() = ntuple(_ -> zeros(T, 3), 3)
    p = ParticleSet{1,T}(2)
    p.v[1] .= (T(1 / 2), T(1 / 4))
    e = ParticleSet{1,T}(2; q = -1, m = 1)
    i = ParticleSet{1,T}(0; q = 1, m = 1)
    e.id .= 3:4
    rng = Xoshiro(824)
    tiny = ldexp(BigFloat(1), exponent(nextfloat(zero(T))) - 2)
    for (label, f) in (
        (:antenna, h -> apply_antenna!(z(), z(), h, g)),
        (:pressure, h -> advance_electron_pressure!(ones(T, 3), z(), h, T(1.5), g)),
        (:radiation, h -> apply_radiation_reaction!(p, (0, 0, 0), (0, 0, 1), h; K = 1, c = 1)),
        (:relaxation, h -> collide_bgk!(p, 1, h; rng)),
        (:neutral, h -> collide_neutral_mcc!(p, h; nσ = 1, T_n = 1, rng)),
        (:ionization, h -> ionize_mcc!(e, i, h; nσ_iz = 1, E_iz = 0.5, rng)),
        (
            :inlet,
            h ->
                inject_face_1d!(p, rng, 0, 1, 1, 1, 1, (0, 0), 0, h, 1, Ref(0.0), Ref(UInt64(100))),
        ),
    )
        record(T, label, f, tiny)
    end
    for M in (EMPIC, EMPIC1D), duration in (tiny, -tiny, prevfloat(BigFloat(2floatmin(T))))
        species = [ParticleSet{1,T}(1; q, m = 1) for q in (-1, 1)]
        st = init_empic!(M(g, species; c = 1), species)
        record(T, M, h -> step_empic!(st, species, h), duration)
        @test st.step[] == Int(BASELINE && !iszero(T(duration)))
    end
end
