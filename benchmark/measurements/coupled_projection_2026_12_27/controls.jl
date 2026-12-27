using HybridPlasmaPIC, Test, FFTW
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
Threads.nthreads() == 1 || error("Use one Julia thread")
FFTW.set_num_threads(1)

# Every node has one moving electron and a resting ion. A colocated
# pair at a fractional position adds zero current to all three components.
function uniform(T, D, shape, heavy, plan)
    n = ntuple(_ -> 4, D)
    g = FourierGrid(n, map(T, n))
    N = prod(n) + 1
    e, i = [ParticleSet{D,T}(N; q, m = 1) for q in (-1, 1)]
    for ps in (e, i)
        for (p, I) in enumerate(CartesianIndices(n)), d = 1:D
            ps.x[d][p] = I[d] - 1
        end
        for d = 1:D
            ps.x[d][end] = T(d / 8)
        end
        ps.weight[end] = heavy ? ldexp(one(T), precision(T) + 6) : one(T)
    end
    for (c, sign) in enumerate((1, -1, 1))
        e.v[c] .= sign
        i.v[c][end] = sign
    end
    domain = shape isa PCS ? :pcs_continuous_v1 : :cic_tsc_continuous_v1
    control = (;
        pair = :projected_euler_heun_v1,
        metric = :component_max_v1,
        domain,
        atol = (x = 1, v = 1, E = 1, B = 1, clock = 1e-5),
        rtol = (x = 0, v = 0, E = 0, B = 0, clock = 0),
        h_min = 1 / 1024,
        h_max = 1 / 32,
        max_trials = 128,
        max_force_evals = 10_000,
        max_deposits = 100_000,
        max_fft_calls = 10_000,
        max_report_cells = 1_000_000,
        plan...,
        source_projection = :stable_v1,
    )
    species = [e, i]
    st = EMPIC(
        g,
        species;
        shape,
        c = 1,
        species_dt = [1, 1],
        event_budget = 64,
        error_control = control,
    )
    init_empic!(st, species)
    work = st.collection
    meter = H._ec_meter(work.schedule.control)
    currents = H._ec_current!(work.stage, species, work.mobile, meter).current
    @test meter.deposits == 6N
    @test all(iszero, st.rho_np1)
    err = maximum(maximum(abs, a .- y) for (a, y) in zip(currents, (-1, 1, -1)))
    @test err <= (shape isa PCS ? 16eps(T) : zero(T))
    println((; T, D, shape, heavy, plan, err))
    return st.g, meter
end

# k=(k0,-k0[,0]). The large longitudinal part vanishes. The transverse
# part along (1,1) retains half the perturbation, and the component
# perpendicular to the plane survives unchanged. For density cos(k⋅x),
# the longitudinal field is sin(k⋅x)*(1,-1)/(2k0).
function oblique(g, meter, T)
    A = T === Float32 ? ldexp(T(1 + 70 / 256), 28) : ldexp(T(1 + 76 / 256), 57)
    δ = eps(A)
    indices = CartesianIndices(g.n)
    wave = [T((0, 1, 0, -1)[mod(I[1] - I[2], 4)+1]) for I in indices]
    density = [T((1, 0, -1, 0)[mod(I[1] - I[2], 4)+1]) for I in indices]
    raw = (A * wave, (-A + δ) * wave, T(3) * wave)
    E = H._spectral_divergence_project!(map(copy, raw), density, g, meter)
    B = H._spectral_divergence_project!(map(copy, raw), nothing, g, meter)
    J = H._empic_correct_current!(
        map(similar, raw),
        raw,
        zero(density),
        density,
        g,
        T(1 / 4),
        meter,
    )
    for (fields, factor) in ((E, 1), (B, 0), (J, -4))
        b = factor / (2Q(g.kvec[1][2]))
        coefficients = (T(Q(δ) / 2 + b), T(Q(δ) / 2 - b), T(3))
        err = maximum(maximum(abs, a .- x .* wave) for (a, x) in zip(fields, coefficients))
        @test err <= 32eps(T) * δ
        println((; T, g.n, factor, err))
    end
end

@testset "Stable controlled sources" begin
    plans = (
        (;),
        (; extended_spectral_range = true),
        (; extended_spectral_range = :integer_fft_v1),
        (; spectral_plan = :fixed_radix2_v1),
    )
    for T in (Float32, Float64),
        D = 1:3,
        plan in plans,
        shape in (CIC(), TSC(), PCS()),
        heavy in (false, true)

        g, meter = uniform(T, D, shape, heavy, plan)
        D > 1 && shape isa CIC && heavy && oblique(g, meter, T)
    end
end
