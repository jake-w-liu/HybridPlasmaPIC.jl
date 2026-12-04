# Core physics extensions: spectral Laplacian, resistive and hyperresistive Ohm's-law
# terms, multi-species charge-weighted moments, and the adiabatic electron-pressure
# equation — each vs an analytic oracle (band-limited ⇒ spectrally exact).

using HybridPlasmaPIC, Test, Random, Statistics

@testset "spectral Laplacian ∇²(sin kx) = −k² sin kx" begin
    # 1-D Nyquist handling is covered in test_operators.jl.
    for (nc, modes) in (((16, 16), (2, 3)), ((8, 8, 8), (1, 2, 1)))
        D = length(nc)
        g = FourierGrid(nc, ntuple(_ -> 2π, D))
        f = Array{Float64,D}(undef, nc)
        for I in CartesianIndices(f)
            f[I] = prod(sin(modes[d] * (Tuple(I)[d] - 1) * g.dx[d]) for d = 1:D)
        end
        @test maximum(abs, laplacian!(similar(f), f, g) .+ sum(abs2, modes) .* f) < 1e-10
    end
end

@testset "§6.5 resistive +ηJ and hyperresistive −ηH ∇²J terms (1D analytic)" begin
    n = 64
    g = FourierGrid((n,), (2π,))
    x = [(i - 1) * g.dx[1] for i = 1:n]
    k = 3.0
    # Bz = cos kx ⇒ Jy = k sin kx, ∇²Jy = −k³ sin kx, (J×B)_y = 0, J_z = 0.
    function electric(; kw...)
        f = HybridFields{1,Float64}((n,))
        fill!(f.n, 1.0)
        f.B[3] .= cos.(k .* x)
        ohms_law!(f, HybridModel(IsothermalElectrons(0.0); kw...), g)
        return f.E
    end
    hall = @. k * sin(k * x) * cos(k * x)

    ηH = 0.05
    E = electric(; ηH)
    @test maximum(abs, E[1] .- hall) < 1e-9                             # Hall (unchanged)
    @test maximum(abs, E[2] .- (@. ηH * k^3 * sin(k * x))) < 1e-8       # +ηH k³ sin(kx)

    η = 0.1
    E = electric(; η)
    @test maximum(abs, E[2] .- (@. η * k * sin(k * x))) < 1e-9          # E_y = η J_y exactly
    @test maximum(abs, E[1] .- hall) < 1e-9                             # E_x = Hall only
    @test maximum(abs, E[3]) < 1e-12                                    # E_z = η J_z = 0
    @test maximum(abs, electric(; η = 2η)[2] .- 2 .* E[2]) < 1e-9       # E_y ∝ η exactly
end

@testset "§6.7 polytropic closure pe = pe0 (n/n0)^γ (oracle)" begin
    nn = [0.5, 1.0, 2.0, 4.0]
    pe = similar(nn)
    clo = PolytropicElectrons(0.7, 2.0, 5 / 3)
    electron_pressure!(pe, nn, clo)
    @test all(pe .≈ 0.7 .* (nn ./ 2.0) .^ (5 / 3))
    @test closure_gamma(clo) ≈ 5 / 3
    electron_pressure!(pe, nn, PolytropicElectrons(0.3, 1.0, 1.0))   # γ=1 ⇒ linear in n
    @test all(pe .≈ 0.3 .* nn)
    iso = IsothermalElectrons(0.4)                                     # isothermal pe = Te n
    electron_pressure!(pe, nn, iso)
    @test all(pe .≈ 0.4 .* nn)
    @test closure_gamma(iso) == 1.0
end

@testset "multi-species charge-weighted moments" begin
    T = Float64
    n = 32
    L = 2π
    g = FourierGrid((n,), (L,))
    nA, nB, uA, uB = 1.0, 0.5, 0.4, -0.8
    function lattice_species(density, drift, seed; q = 1.0)
        ps = ParticleSet{1,T}(64 * n; q)
        load_lattice_1d!(ps, 0.0, L)
        set_density_weight!(ps, density, g)
        load_quiet_velocities!(ps, MersenneTwister(seed), (drift, 0.0, 0.0), (0.0, 0.0, 0.0))
        return ps
    end
    psA = lattice_species(nA, uA, 1)
    psB = lattice_species(nB, uB, 2; q = 2.0)
    species = [psA, psB]
    f = HybridFields{1,T}((n,))
    ntmp = zeros(T, n)
    mtmp = ntuple(_ -> zeros(T, n), 3)
    works = [Vector{T}(undef, nparticles(psA)), Vector{T}(undef, nparticles(psB))]
    compute_moments_multi!(f, species, g, CIC(), 1e-6; ntmp, mtmp, works)
    charge_density = psA.q * nA + psB.q * nB
    charge_weighted_u = (psA.q * nA * uA + psB.q * nB * uB) / charge_density
    @test isapprox(mean(f.n), charge_density; rtol = 0.02)                       # Σ q_s n_s
    @test isapprox(mean(f.ui[1]), charge_weighted_u; rtol = 0.02)
    @test (@allocated compute_moments_multi!(f, species, g, CIC(), 1e-6; ntmp, mtmp, works)) <= 128

    args = (f, species, g, CIC(), 1e-6)
    @test_throws DimensionMismatch compute_moments_multi!(args...; ntmp = ntmp[2:end], mtmp, works)
    @test_throws DimensionMismatch compute_moments_multi!(args...; ntmp, mtmp, works = works[1:1])
end

@testset "compute_moments_multi! validates inputs before mutation" begin
    T = Float64
    g = FourierGrid((8,), (2π,))
    f = HybridFields{1,T}((8,))
    ntmp = zeros(T, 8)
    mtmp = ntuple(_ -> zeros(T, 8), 3)
    fill!(f.n, 1.0)
    foreach(c -> fill!(f.ui[c], c + 1.0), 1:3)
    before = (copy(f.n), map(copy, f.ui))
    empty_species = [ParticleSet{1,T}(0)]
    works = [Vector{T}(undef, 0)]
    for bad in (0.0, NaN)
        args = (f, empty_species, g, NGP(), bad)
        @test_throws ArgumentError compute_moments_multi!(args...; ntmp, mtmp, works)
        @test (f.n, f.ui) == before
    end
    # A mis-sized PER-SPECIES works (index ≥ 2) must also leave f untouched: the per-element
    # works check runs before any fill!/deposit, not half-way through the species loop.
    two = [ParticleSet{1,T}(3), ParticleSet{1,T}(4)]
    badworks = [Vector{T}(undef, 3), Vector{T}(undef, 99)]      # works[2] length ≠ 4
    args = (f, two, g, NGP(), 1e-6)
    @test_throws DimensionMismatch compute_moments_multi!(args...; ntmp, mtmp, works = badworks)
    @test (f.n, f.ui) == before
end

@testset "electron pressure equation (analytic single step)" begin
    n = 64
    g = FourierGrid((n,), (2π,))
    x = [(i - 1) * g.dx[1] for i = 1:n]
    k = 1.0
    γe = 5 / 3
    dt = 1e-3
    # (a) uniform p_e, compressive flow ⇒ −γe p_e ∇·u_e
    p0 = 0.7
    A = 0.1
    pe = fill(p0, n)
    advance_electron_pressure!(pe, (A .* sin.(k .* x), zeros(n), zeros(n)), dt, γe, g)
    @test maximum(abs, (pe .- p0) .- (@. -dt * γe * p0 * A * k * cos(k * x))) < 1e-12
    # (b) advection by a uniform flow ⇒ −u_e·∇p_e
    ε = 0.05
    u0 = 0.3
    pe = @. p0 * (1 + ε * cos(k * x))
    pe0 = copy(pe)
    advance_electron_pressure!(pe, (fill(u0, n), zeros(n), zeros(n)), dt, γe, g)
    @test maximum(abs, (pe .- pe0) .- (@. dt * u0 * p0 * ε * k * sin(k * x))) < 1e-12
end

@testset "electron pressure rejects invalid inputs before mutation" begin
    g = FourierGrid((8,), (2π,))
    pe = collect(range(0.5, 0.8; length = 8))
    ue = (fill(0.1, 8), zeros(8), zeros(8))
    pe0 = copy(pe)
    # One case per failed condition: sign (or zero) and finiteness.
    for dt in (-0.1, Inf)
        @test_throws ArgumentError advance_electron_pressure!(pe, ue, dt, 5 / 3, g)
        @test pe == pe0
    end
    for γe in (0.0, Inf)
        @test_throws ArgumentError advance_electron_pressure!(pe, ue, 0.01, γe, g)
        @test pe == pe0
    end
    badue = (zeros(7), zeros(8), zeros(8))
    @test_throws DimensionMismatch advance_electron_pressure!(pe, badue, 0.01, 5 / 3, g)
    @test pe == pe0
    badpe = pe[1:7]
    @test_throws DimensionMismatch advance_electron_pressure!(badpe, ue, 0.01, 5 / 3, g)
    @test badpe == pe0[1:7]
    @test advance_electron_pressure!(pe, ue, 0.0, 5 / 3, g) === pe
    @test pe == pe0
end

@testset "electron pressure: adiabatic invariant pe/n^γe conserved (energy closure)" begin
    # Integration-level check: evolving p_e (adiabatic equation) and n (continuity
    # ∂t n = −∇·(n u)) under the SAME compressive flow must materially conserve the
    # entropy s = p_e/n^γe — the adiabatic energy closure. A wrong compression
    # coefficient breaks it (measured drift: 1.4e-5 with γe=5/3, but 3.3e-2 / 2.2e-2
    # with γe=2/3 / 1.0).
    n = 64
    g = FourierGrid((n,), (2π,))
    x = [(i - 1) * g.dx[1] for i = 1:n]
    γe = 5 / 3
    ux = 0.4 .* sin.(x)
    ue = (ux, zeros(n), zeros(n))
    dens = fill(1.0, n)
    pe = fill(0.5, n)
    s0 = pe ./ dens .^ γe                       # uniform initial entropy
    dt = 2e-3
    divnu = similar(dens)
    for _ = 1:40
        divergence!(divnu, (dens .* ux, zeros(n), zeros(n)), g)  # ∇·(n u)
        advance_electron_pressure!(pe, ue, dt, γe, g)
        @. dens += -dt * divnu
    end
    @test maximum(abs, (pe ./ dens .^ γe) .- s0) / maximum(abs, s0) < 1e-3
end
