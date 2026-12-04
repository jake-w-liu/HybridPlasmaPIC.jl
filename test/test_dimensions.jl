# DIM-001/002 — dimensional reduction. The D-parametric operators, field model,
# and integrator must reduce a configuration that is uniform along the extra
# axis exactly to the corresponding lower-dimensional problem.

using HybridPlasmaPIC, Test, LinearAlgebra, Random

# Gradient, curl and Ohm's law on `glo` must equal the high-D results on `ghi`
# for the same data replicated by `rep` along the extra (last) axis of `ghi`.
function dim_check_reduction(glo, ghi, rep)
    T = Float64
    Dlo, Dhi = length(glo.n), length(ghi.n)
    rnd(seed) = randn(MersenneTwister(seed), glo.n...)
    vec3(g) = ntuple(_ -> zeros(T, g.n...), 3)

    f = rnd(1)
    grlo = ntuple(_ -> zeros(T, glo.n...), Dlo)
    grhi = ntuple(_ -> zeros(T, ghi.n...), Dhi)
    gradient!(grlo, f, glo)
    gradient!(grhi, rep(f), ghi)
    for d = 1:Dlo
        @test maximum(abs, grhi[d] .- rep(grlo[d])) < 1e-12
    end
    @test maximum(abs, grhi[Dhi]) < 1e-12               # derivative along the uniform axis

    A = ntuple(_ -> rnd(2), 3)
    Blo, Bhi = vec3(glo), vec3(ghi)
    curl!(Blo, A, glo)
    curl!(Bhi, map(rep, A), ghi)
    for c = 1:3
        @test maximum(abs, Bhi[c] .- rep(Blo[c])) < 1e-12
    end

    model = HybridModel(IsothermalElectrons(0.5))
    hlo = HybridFields{Dlo,T}(glo.n)
    hhi = HybridFields{Dhi,T}(ghi.n)
    n = 1 .+ 0.1 .* rnd(3)
    hlo.n .= n
    hhi.n .= rep(n)
    for c = 1:3
        u, b = rnd(10 + c), rnd(20 + c)
        hlo.ui[c] .= u
        hhi.ui[c] .= rep(u)
        hlo.B[c] .= b
        hhi.B[c] .= rep(b)
    end
    ohms_law!(hlo, model, glo)
    ohms_law!(hhi, model, ghi)
    for c = 1:3
        @test maximum(abs, hhi.E[c] .- rep(hlo.E[c])) < 1e-12
    end
end

@testset "DIM operators: 1D ≡ y-uniform 2D (exact)" begin
    nx, ny, L = 16, 8, 2π
    dim_check_reduction(
        FourierGrid((nx,), (L,)),
        FourierGrid((nx, ny), (L, L)),
        a -> repeat(a, 1, ny),
    )
end

@testset "DIM-002 operators: 2D ≡ z-uniform 3D (exact)" begin
    nx, ny, nz, L = 12, 10, 8, 2π
    dim_check_reduction(
        FourierGrid((nx, ny), (L, L)),
        FourierGrid((nx, ny, nz), (L, L, L)),
        a -> repeat(reshape(a, nx, ny, 1), 1, 1, nz),
    )
end

@testset "DIM-001 2D integrator: y-invariant ion-acoustic ≡ 1D" begin
    T = Float64
    nx, ny, L = 32, 4, 2π
    Te = 1.0
    mx = 1
    k = 2π * mx / L
    g = FourierGrid((nx, ny), (L, L))
    counts = (nx * 8, ny * 8)               # cell-centered lattice: 64 particles/cell, y-uniform
    N = prod(counts)
    ps = ParticleSet{2,T}(N)
    load_lattice!(ps, (0.0, 0.0), (L, L), counts)
    set_density_weight!(ps, 1.0, g)
    load_quiet_velocities!(ps, MersenneTwister(8), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    for p = 1:N
        ps.v[1][p] += 0.005 * sin(k * ps.x[1][p])   # x-only perturbation
    end
    st = HybridStepper(g, HybridModel(IsothermalElectrons(Te)), CIC(), N)  # B0=0
    init!(st, ps)
    dt = 0.02
    series = Float64[]
    ymode_max = 0.0
    for _ = 1:700
        step!(st, ps, dt)
        push!(series, real(mode_amplitude(st.fields.n, g, (mx, 0))))
        ymode_max = max(ymode_max, abs(mode_amplitude(st.fields.n, g, (0, 1))))  # spurious y-structure
    end
    @test all(isfinite, series)
    # x-mode oscillates at the 1D ion-acoustic frequency
    zc = [i for i = 2:length(series) if series[i-1] < 0 && series[i] >= 0]
    @test length(zc) >= 2
    per = (zc[end] - zc[1]) / (length(zc) - 1) * dt
    @test abs(2π / per - k * sqrt(Te)) / (k * sqrt(Te)) < 0.04
    # y-structure stays at particle-noise level, far below the x-signal amplitude
    @test ymode_max < 0.1 * maximum(abs, series)
end
