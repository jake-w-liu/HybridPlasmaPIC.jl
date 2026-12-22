# The energies and momenta of a hybrid plasma and the work of its electric field.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

function ions(m::T, w, v; q = 1) where {T}
    ps = ParticleSet{1,T}(length(w); q, m)
    ps.weight .= w
    foreach(c -> ps.v[c] .= getindex.(v, c), 1:3)
    return ps
end
nobody(T) = ions(T(1), [], [])

@testset "Work and heating rates are sums over the cells" begin
    g = FourierGrid((4, 3), (2.0, 2.25)) # A cell has the volume 3/8.
    J, E = ntuple(c -> [i - c * j for i = 1.0:4, j = 1.0:3], 3), ntuple(c -> fill(c / 4, 4, 3), 3)
    rate = sum(c -> J[c] .* c ./ 4, 1:3)
    @test jdotE_density(J, E) == rate
    @test electric_work(J, E, g) == 3 / 8 * sum(rate)
    squares = sum(j -> sum(abs2, j), J)
    @test resistive_dissipation(J, 0.5, g) == 3 / 16 * squares
end

# The components are proportional to 1, 2 and 3, and the squares of the profile add up to 10.
@testset "The resistive heating is rounded once for factors of any size" begin
    for (T, s, η, L) in (
        (Float64, 1, 0.5, 2),
        (Float64, 2.0^-600, 0.5, 2.0^1000),
        (Float64, 2.0^600, 0.5, 2.0^-700),
        (Float64, 2.0^600, 2.0^-300, 2.0^-500),
        (Float64, 0, 0.5, 2),
        (Float64, Inf, 0.5, 2),
        (Float32, 1, 0.5, 2),
        (Float32, 2.0^-100, 0.5, 2.0^120),
    )
        J, g = ntuple(c -> T.(c * s .* [2, 1, -1, -2]), 3), FourierGrid((4,), (T(L),))
        @test resistive_dissipation(J, η, g) === T(140 * big(s)^2 * η * L / 4)
    end
end

# The current of the field b*cos(k*x) along z has the amplitude b*k along y.
@testset "The inertia of the electrons stores half of de2*J^2" begin
    for (T, b, s, de2) in (
        (Float64, 1 / 4, 1, 0.3),
        (Float64, 2.0^-530, 2.0^100, 2.0^200),
        (Float64, 2.0^500, 2.0^-100, 2.0^-300),
        (Float32, 1 / 4, 1, 0.3),
        (Float32, 2.0^-70, 2.0^20, 2.0^40),
    )
        g, z = FourierGrid((4,), (T(2pi * s),)), zeros(T, 4)
        budget = energy_budget(nobody(T), (z, z, T[b, 0, -b, 0]), z, IsothermalElectrons(1), g; de2)
        inertia = de2 * (big(b) / s)^2 * 2pi * s / 4
        @test budget.electron_inertia ≈ inertia rtol = 64eps(T)
        @test budget.total ≈ inertia + big(b)^2 * 2pi * s / 4 rtol = 64eps(T)
    end
end

const G, N, P = FourierGrid((4,), (2.0,)), [1, 2, 4, 1 / 2], [1.0, 2, 3, 2]
# The sum of n*log(n) is 9.5*log(2). Gyrotropic electrons feel a field of the size b.
closures(b) = (
    (IsothermalElectrons(0.5), 0.25 * 9.5 * log(2)),
    (PolytropicElectrons(3.0, 2.0, 1.0), 0.75 * 9.5 * log(2)),
    (PolytropicElectrons(3.0, 2.0, 2.0), 1.5 * sum(abs2, N ./ 2)),
    (PolytropicElectrons(3.0, 2.0, 0.5), -3 * sum(sqrt, N ./ 2)),
    (CGLElectrons{Float64}(2 / b, 3 * (b / 4)^2), 0.5 * (2 * sum(N) + 3 / 32 * sum(N .^ 3))),
    (EvolvingElectrons(1.5), 8),
    (ConductingElectrons(1.5; κ = 1), 8),
)
stored(closure) = H._evolves_pressure(closure) ? P : nothing

@testset "The budget lists every energy once, $T" for T in (Float32, Float64)
    # The kinetic energies are 25/2 and 4, and the squared field is 169.
    species = [ions(T(1), [2, 3], [(1, 2, 0), (0, -1, 2)]), ions(T(2), [1], [(2, 0, 0)])]
    g, B = FourierGrid((4,), (T(2),)), map(b -> fill(T(b), 4), (3, 4, 12))
    for (closure, energy) in closures(13.0)
        pe = stored(closure)
        pe === nothing || (pe = T.(pe))
        for (ps, kinetic) in ((species, 16.5), (species[1], 12.5), (species[1:0], 0))
            budget = energy_budget(ps, B, T.(N), closure, g; pe)
            @test (budget.kinetic, budget.magnetic, budget.electron_inertia) == (kinetic, 169, 0)
            @test budget.electron_internal ≈ energy rtol = 8eps(T)
            @test budget.total ≈ kinetic + 169 + energy rtol = 8eps(T)
        end
    end
    budget = energy_budget(species, B, T.(N), IsothermalElectrons(big(0.5)), g; de2 = 0.1)
    @test budget.total ≈ 185.5 + 0.25 * 9.5 * log(2) rtol = 8eps(T)
end

@testset "The total is exact although parts of it are too large" begin
    # The ions have the energy -2^1024 and the field has the energy 2^1024.
    b = 2.0^512
    negative, B = ions(1.0, [-2.0^1023], [(2, 0, 0)]), (fill(b, 4), zeros(4), zeros(4))
    for (closure, energy) in closures(b)
        pe = stored(closure)
        for de2 in (pe === nothing ? (0, 0.1) : (0,))
            budget = energy_budget(negative, B, N, closure, G; pe, de2)
            @test (budget.kinetic, budget.magnetic) == (-Inf, Inf)
            @test budget.total ≈ energy rtol = 8eps()
        end
    end
    # Without cancellation the total is infinite. An infinite weight leaves no exact sum.
    @test energy_budget(negative, 0 .* B, N, IsothermalElectrons(0.5), G).total == -Inf
    endless = ions(1.0, [Inf], [(2, 0, 0)])
    @test energy_budget(endless, 0 .* B, N, IsothermalElectrons(0.5), G).total == Inf
    # Electrons of a uniform density have the energy 6 for γ = 2 and -12 for γ = 1/2.
    for (γ, w, total) in ((2, -10, 1), (2, -12, 0), (0.5, 22, -1))
        ps, closure = ions(1.0, [w], [(1, 0, 0)]), PolytropicElectrons(3.0, 2.0, γ)
        @test energy_budget(ps, 0 .* B, fill(2.0, 4), closure, G).total == total
    end
    cold = energy_budget(nobody(Float64), 0 .* B, zeros(4), EvolvingElectrons(), G; pe = zeros(4))
    @test cold.total == 0
end

@testset "The momentum of a plasma is that of its ions" begin
    species = [ions(1.0, [2, 3], [(1, 2, 0), (0, -1, 2)]), ions(2.0, [1], [(2, 0, 0)])]
    B = ntuple(_ -> ones(4), 3)
    for (ps, momentum) in ((species, (6, 1, 6)), (species[1], (2, 1, 6)), (species[1:0], (0, 0, 0)))
        @test total_momentum(ps) == momentum
        @test momentum_budget(ps, B, G) == (; particle = momentum, total = momentum)
    end
end

@testset "Invalid input is refused" begin
    B, short, one4 = ntuple(_ -> ones(4), 3), (ones(4), ones(4), ones(3)), ones(4)
    budget(closure = IsothermalElectrons(1); B = B, n = one4, options...) =
        () -> energy_budget(nobody(Float64), B, n, closure, G; options...)
    check_inputs(
        "energy requires de2 = 0" => budget(EvolvingElectrons(); de2 = 1, pe = P),
        "de2 must be finite and non-negative" => budget(; de2 = -1),
        "stored pressure must match" => budget(EvolvingElectrons(); pe = Float32.(P)),
        "B[3] size (3,)" => budget(; B = short),
        "n size (3,)" => budget(; n = ones(3)),
        "does not accept an alternate pe" => budget(CGLElectrons{Float64}(2, 3); pe = P),
        "does not accept an alternate pe" => budget(; pe = P),
        "B[3] size (3,)" => () -> momentum_budget(nobody(Float64), short, G),
        "must specify its particle dimension" => () -> total_momentum(ParticleSet[]),
        "J[3] size (3,)" => () -> electric_work(short, B, G),
        "E[3] size (3,)" => () -> electric_work(B, short, G),
        "JdotE_input[6] axes" => () -> jdotE_density(B, short),
        "J[3] size (3,)" => () -> resistive_dissipation(short, 1, G),
        "η must be finite and non-negative" => () -> resistive_dissipation(B, -1, G),
    )
    # Gyrotropic electrons have no energy without a magnetic field.
    @test isnan(electron_internal_energy(one4, CGLElectrons{Float64}(2, 3), G))
end
