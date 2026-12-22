# The parameters of the closures of the electrons.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const MASS = (; electron_mass = 0.1)
const ALIGNED = (; κ_parallel = 3, κ_perpendicular = 2)
const JOINT = (; kappa_parallel = 3, kappa_perpendicular = 2)
# The types of conducting electrons, their conductivities and their other parameters.
const CONDUCTING = (
    (ConductingElectrons, (; κ = 3), (;)),
    (FieldAlignedConductingElectrons, ALIGNED, (;)),
    (FluxLimitedConductingElectrons, (; kappa = 3), MASS),
    (FieldAlignedFluxLimitedConductingElectrons, ALIGNED, MASS),
    (FieldAlignedSpitzerConductingElectrons, ALIGNED, MASS),
    (FaceFluxLimitedConductingElectrons, (; kappa = 3), MASS),
    (JointFaceFluxLimitedConductingElectrons, JOINT, MASS),
)

@testset "Every closure keeps its parameters" begin
    for (closure, γ, anisotropic) in (
        (IsothermalElectrons(2), 1, false),
        (PolytropicElectrons(3, 2, 1.5), 1.5, false),
        (CGLElectrons(6, 2, 3, 4), 5 / 3, true),
        (EvolvingElectrons(1.5), 1.5, false),
        (TransportElectrons(1.5), 1.5, false),
        ((type(1.5; law..., rest...), 1.5, false) for (type, law, rest) in CONDUCTING)...,
    )
        @test H.closure_gamma(closure) == γ && H.is_anisotropic(closure) == anisotropic
        H._evolves_pressure(closure) || continue
        # These electrons have no pressure law.
        @test_throws "requires stored pressure" electron_pressure!([1.0], [1.0], closure)
    end
    # The parallel coefficient is 2*4^2/3^3, and the pressures follow the density and the field.
    closure = CGLElectrons(6, 2, 3, 4)
    @test (closure.Cperp, closure.Cpar) == (1 / 2, 32 / 27)
    @test H.cgl_pperp(closure, 3, 2) == 3
    @test H.cgl_ppar(closure, 3, 2) ≈ 8 rtol = 4eps()
    # The product of the density and the field is too large.
    @test CGLElectrons(1e308, 0, 1e308, 2).Cperp == 1 / 2
    @test electron_pressure!(zeros(2), [3, -1.0], IsothermalElectrons(2)) == [6, -2]
    @test EvolvingCGLElectrons(1).minimum_B === 1.0
    @test EvolvingCGLElectrons(0.1f0).minimum_B === 0.1f0
    @test EvolvingCGLElectrons().minimum_B === 1e-12
    @test H.is_anisotropic(EvolvingCGLElectrons())
    pressure(closure) = () -> electron_pressure!([1.0], [1.0], closure)
    check_inputs(
        "has no scalar electron pressure" => pressure(closure),
        "require both stored pressures" => pressure(EvolvingCGLElectrons()),
    )
end

@testset "Conductivities must survive the precision of the grid" begin
    for (type, law, rest) in CONDUCTING
        # Change the last conductivity, which is the smaller one.
        name = last(keys(law))
        with(value) = type(5 / 3; law..., rest..., (; name => value)...)
        @test H._electron_conductivity(with(2), Float32) === (length(law) == 1 ? 2.0f0 : 3.0f0)
        single() = type{Float32}(5 / 3; law..., rest..., (; name => 1e-60)...)
        mode() = without_subnormals(() -> H._electron_conductivity(with(2), Float64))
        check_inputs(
            "must be nonnegative" => () -> with(-1),
            "underflows to zero" => single,
            "underflows to zero" => () -> H._electron_conductivity(with(1e-60), Float32),
            "nearest rounding and gradual underflow" => mode,
        )
        isempty(rest) && continue
        check_inputs(
            "Float32 or Float64" => () -> with(big(2.0)),
            "Float32 or Float64" => () -> H._electron_conductivity(with(2), Float16),
        )
    end
    @test H._electron_conductivity(EvolvingElectrons(), Float32) === 0.0f0
end

@testset "Invalid parameters are refused" begin
    for type in (EvolvingElectrons, TransportElectrons)
        check_inputs(
            "electron γ must be greater than one" => () -> type(1),
            "γ must be finite" => () -> type(Inf),
        )
    end
    for (type, law, rest) in CONDUCTING
        # This index is one in Float32.
        check_inputs(
            "must be greater than one" => () -> type(1; law..., rest...),
            "must be greater than one" => () -> type{Float32}(1 + 1e-12; law..., rest...),
        )
        for name in (:electron_mass, :alpha, :reference_temperature, :magnetic_scale)
            hasmethod(type, Tuple{Float64}, (keys(law)..., keys(rest)..., name)) || continue
            with(value) = (; law..., rest..., name => value)
            check_inputs(
                "$name must be positive" => () -> type(1.5; with(0)...),
                "$name must be positive" => () -> type{Float32}(1.5; with(1e-60)...),
                "$name must be positive" =>
                    () -> H._electron_conductivity(type(1.5; with(1e-60)...), Float32),
            )
        end
    end
    flux(; options...) = FluxLimitedConductingElectrons(; kappa = 1, MASS..., options...)
    joint(; options...) = JointFaceFluxLimitedConductingElectrons(; JOINT..., MASS..., options...)
    check_inputs(
        "conductivity must be :constant or :spitzer" => () -> flux(; conductivity = :other),
        "cannot exceed kappa_parallel" => () -> joint(; kappa_perpendicular = 4),
        "Te must be finite and non-negative" => () -> IsothermalElectrons(-1),
        "pe0 must be finite and non-negative" => () -> PolytropicElectrons(-1, 1, 1),
        "n0 must be finite and positive" => () -> PolytropicElectrons(1, 0, 1),
        "γ must be finite and positive" => () -> PolytropicElectrons(1, 1, 0),
        "p_perp0 must be finite and non-negative" => () -> CGLElectrons(-1, 1, 1, 1),
        "p_par0 must be finite and non-negative" => () -> CGLElectrons(1, -1, 1, 1),
        "n0 must be finite and positive" => () -> CGLElectrons(1, 1, 0, 1),
        "B0 must be finite and positive" => () -> CGLElectrons(1, 1, 1, 0),
        "coefficient exceeds numeric range" => () -> CGLElectrons(1e300, 0, 1e-10, 1),
        "coefficient exceeds numeric range" => () -> CGLElectrons(0, 1, 1e-110, 1),
        "perpendicular invariant coefficient is below" => () -> CGLElectrons(1, 0, 1e200, 1e200),
        "parallel invariant coefficient is below" => () -> CGLElectrons(0, 1, 1e110, 1),
        "minimum_B must be finite and positive" => () -> EvolvingCGLElectrons(0),
    )
end
