using HybridPlasmaPIC, Random, Test

# Both collisional wrappers must construct, initialize and advance through their
# public constructors; a type-header error makes construction impossible.
function collisional_wrapper_species(::Type{T}) where {T}
    g = FourierGrid((8,), (one(T),))
    electrons = ParticleSet{1,T}(4; q = -one(T), m = one(T))
    ions = ParticleSet{1,T}(4; q = one(T), m = T(4))
    for ps in (electrons, ions)
        ps.x[1] .= T[0.1, 0.35, 0.6, 0.85]
        ps.weight .= one(T)
    end
    electrons.v[1] .= T[0.01, -0.02, 0.015, -0.005]
    return g, [electrons, ions]
end

@testset "Collisional wrappers construct and advance" begin
    # Each supported precision is paired with one of the two supported RNG types.
    for (T, rng) in ((Float64, Xoshiro(1)), (Float32, MersenneTwister(1)))
        o = one(T)
        kw = (; dt = T(0.01), rng, coulomb_log = T(10), epsilon0 = o, weight_to_number = o)
        for (Wrapper, build) in (
            (CollisionalEMPICStepper, (g, s) -> EMPIC(g, s; mobile = Bool[true, true])),
            (CollisionalElectrostaticPIC, ElectrostaticPIC),
        )
            g, species = collisional_wrapper_species(T)
            st = Wrapper(build(g, species), species; kw...)
            @test st isa Wrapper
            init!(st, species)
            step!(st, species, T(0.01))
            @test all(ps -> all(isfinite, ps.v[1]), species)
        end
    end
end
