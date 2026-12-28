# A packet on the interior of the Case 42/46 geometry.
# Four phase offsets leave only the slowly varying magnetic envelope pressure.
using HybridPlasmaPIC, Random, LinearAlgebra, FFTW, Test
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
println((;
    VERSION,
    julia = Threads.nthreads(),
    BLAS = BLAS.get_num_threads(),
    FFTW = FFTW.get_num_threads(),
    source = pathof(HybridPlasmaPIC),
))
@assert VERSION >= v"1.13" && Threads.nthreads() == BLAS.get_num_threads() == 1
@assert samefile(pkgdir(HybridPlasmaPIC), pwd())
include(joinpath(pwd(), "validation", "42_preisser2020_oblique_shock", "shock.jl"))
const A = 0.5
const X0, X1 = 12.0, 18.0
const L = (24.0, 1.0)
const BG = (cosd(_OBLIQUE_SHOCK.angle), sind(_OBLIQUE_SHOCK.angle), 0.0)
const realF = A^2 / 4 * (1 - 1 / 4)
a(x) = (1 - cospi(x / 12)) / 2
function initialize(h, mode, phase, law)
    cells = Int.(L ./ h)
    op = MixedShockOperators((cells[1] + 1, cells[2]), L)
    B = map(v -> fill(v, op.n), BG)
    xyz = op.coordinates[1]
    B[3] .= A .* a.(xyz) .* cospi.(mode .* (xyz ./ h) .+ phase)
    f, U, sigma = _OBLIQUE_BASE.fraction, _OBLIQUE_SHOCK.drift, _OBLIQUE_SHOCK.proton_spread
    closed = OpenHallReservoir(1.0, -1.0, 0.0)
    src = NTuple{2,OpenHallReservoir{Float64}}[]
    # Eight symmetric beams for the first two velocity moments, one set per cell and species.
    ions = map(1:2) do s
        rho = s == 1 ? 1 - f : f
        w = rho * h^2 / 8
        ps = ParticleSet{2,Float64}(prod(cells) * 8; q = Float64(s), m = Float64(s * s))
        for (i, idx) in enumerate(CartesianIndices((cells..., 8)))
            ps.x[1][i] = h * (idx[1] - 0.5)
            ps.x[2][i] = h * (idx[2] - 0.5)
            for j = 1:3
                ps.v[j][i] = (j == 1 ? -U : 0.0) + (isodd((idx[3] - 1) >> (j - 1)) ? sigma : -sigma)
            end
            ps.id[i] = global_particle_id(i; species = s - 1)
            ps.weight[i] = w
        end
        push!(
            src,
            (closed, OpenHallReservoir(rho, U, sigma; tangent_spread = (sigma, sigma), weight = w)),
        )
        ps
    end
    m = HybridModel(PolytropicElectrons(0.25, 1.0, 5 / 3))
    st = OpenHallHybrid(
        op,
        m,
        ions,
        src;
        pressure_force = law,
        rng = Xoshiro(1001),
        ion_boundary = (:specular, :absorbing),
        targets = (BG[2:3], BG[2:3]),
        B,
        normal_field = BG[1],
        field_rtol = 1.e-6,
        max_levels = 12,
        max_births = 100,
        max_particles = 16 * prod(cells) + 100,
        max_draws = 10000,
    )
    init!(st, ions)
    @test maximum(abs.(st.fields.n .- (1 + f))) < 4e-15
    @test maximum(abs.(st.fields.ui[1] .+ U)) < 4e-15
    return st, ions
end
function run(h, mode, phase, law, dt)
    st, ions = initialize(h, mode, phase, law)
    idx0, idx1 = (1 + Int(X0 / h)), (1 + Int(X1 / h))
    fields = st.fields
    F = fields.n .* (fields.E[1] .+ fields.ui[2] .* fields.B[3] .- fields.ui[3] .* fields.B[2])
    G = fields.J[2] .* fields.B[3] .- fields.J[3] .* fields.B[2]
    @test F[idx0:idx1, :] ≈ G[idx0:idx1, :] atol = 1.e-13
    trapezoid(f) = h^2 / L[2] * sum(((f[idx0:idx1-1, :] + f[idx0+1:idx1, :]) / 2))
    before = map(p -> (findall(x -> X0 <= x < X1, p.x[1]), copy(p.v[1]), copy(p.id)), ions)
    step!(st, ions, dt)
    @test st.last_report.exits == 0
    impulse = 0.0
    for (p, (idx, v, ids)) in zip(ions, before)
        @test ids == p.id[1:length(v)]
        impulse += p.m * sum(p.weight[i] * (p.v[1][i] - v[i]) for i in idx)
    end
    return trapezoid(F), impulse / (dt * L[2])
end
function packet(h, mode, law)
    d(x) = a(x) * (a(x + h) + a(x - h)) / 2
    target = cospi(mode) * A^2 / 4 * (d(X0) - d(X1))
    errors = Float64[]
    for dt in (0.01, 0.005, 0.0025)
        results = [run(h, mode, phase, law, dt) for phase in (0.0, 0.5, 1.0, 1.5)]
        field = sum(first, results) / 4
        ion = sum(last, results) / 4
        @test isapprox(field, target; atol = 1.e-13)
        if mode != 0.5
            @test sign(ion) == sign(target)
        end
        println((; h, mode, dt, law, continuum = realF, target, field, ion))
        flush(stdout)
        push!(errors, abs(ion - target))
    end
    @test all(diff(errors) .< 0)
end
@testset "Envelope pressure" begin
    for law in (:enthalpy_gradient, :pressure_gradient), h in (0.5, 0.25), mode in (0.25, 0.5, 0.75)
        packet(h, mode, law)
    end
end
println((; rss = Sys.maxrss()))

# At fixed k = 3π/2 the sign change recovers as kΔx falls below π/2.
# This test does not compare profiles or change either solver.
@testset "Fixed physical wavelength" begin
    ratios = Float64[]
    for h in (0.5, 0.25, 0.125)
        mode = 1.5h
        values = [run(h, mode, q / 2, :enthalpy_gradient, 0.0025) for q = 0:3]
        node = sum(first, values) / 4
        ion = sum(last, values) / 4
        d(x) = a(x) * (a(x + h) + a(x - h)) / 2
        target = cospi(mode) * A^2 / 4 * (d(X0) - d(X1))
        @test abs(node - target) < 1.e-13
        @test sign(ion) == sign(target)
        @test (ion > 0) == (h < 1 / 3)
        push!(ratios, node / realF)
        println((; h, mode, node, ion, continuum = realF, fixed_k_ratio = last(ratios)))
    end
    @test issorted(ratios)
end
