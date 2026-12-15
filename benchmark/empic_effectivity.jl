# P30: julia --startup-file=no --project=. benchmark/empic_effectivity.jl
# One Float64 planar plasma oscillation with nonzero current and field feedback.
# A complete shifted lattice per species keeps every deposition spatially
# uniform. Thus rho = Bz = Ex = 0 and no marker moves in x. With unit masses,
# v_y,s = q_s u, u' = Ey and Ey' = -sum(n_s q_s^2) u. This mode isolates time
# integration and population scaling. It does not test spatial convergence.
module EMPICEffectivityCampaign
using HybridPlasmaPIC

const CELLS = 8
const CHARGES = (1.0, -3.0)
const DENSITIES = (3 / 16, 1 / 16)
const OMEGA2 = sum(DENSITIES .* CHARGES .^ 2)
const AMPLITUDE = 1 / 16 # both u(0) and Ey(0)
const DURATION = 1 / 8

function solution(t)
    w = sqrt(OMEGA2)
    s, c = sincos(w * t)
    return (u = AMPLITUDE * (c + s / w), E = AMPLITUDE * (c - w * s))
end

function population(q, density)
    ps = ParticleSet{1,Float64}(CELLS; q, m = 1)
    for i = 1:CELLS
        ps.x[1][i] = (i - 1 + 1 / 4) / CELLS
    end
    fill!(ps.weight, density / CELLS)
    fill!(ps.v[2], q * AMPLITUDE)
    return ps
end

function proposal(shape, tight, tol)
    # Even the smaller charge dominates the field and the other population
    # when its velocity tolerance is eight times tighter.
    v = ntuple(i -> i == tight ? tol : 8tol, 2)
    return (
        pair = :projected_euler_heun_v1,
        metric = :component_max_v1,
        domain = shape isa PCS ? :pcs_continuous_v1 : :cic_tsc_continuous_v1,
        atol = (x = 8tol, v = v, E = 8tol, B = 8tol, clock = 128eps(Float64)),
        rtol = (x = 0.0, v = 0.0, E = 0.0, B = 0.0, clock = 0.0),
        h_min = DURATION / 64,
        h_max = DURATION,
        max_trials = 128,
        max_force_evals = 100_000,
        max_deposits = 1_000_000,
        max_fft_calls = 100_000,
        max_report_cells = 2_000_000,
    )
end

function run_case(shape, tight, level)
    # Euler-Heun separation is |q| omega^2 |u| h^2/2. At h = duration/2^level
    # this gives first-step norms 3/11 and 9/11. During this short oscillation
    # 1 <= u/u(0) <= 9/8, so neither the growth nor rejection boundary is hit
    # after the initial level cuts. Each run ends at the same physical time.
    tol = (11 / 8192) / 4^level
    control = proposal(shape, tight, tol)
    rows = [population(CHARGES[i], DENSITIES[i]) for i = 1:2]
    es = EMPIC1D(
        FourierGrid((CELLS,), (1.0,)),
        rows;
        c = 1.0,
        shape,
        species_dt = [0.5, 0.5],
        event_budget = 64,
        error_control = control,
    )
    fill!(es.Ey, AMPLITUDE)
    init_empic!(es, rows)
    step_empic!(es, rows, DURATION)
    report = electromagnetic_diagnostics(es, rows).last_error_control_report
    h = DURATION / 2^level
    @assert length(report.rejections) == level
    @assert all(r -> r.reason === :embedded_defect, report.rejections)
    @assert length(report.intervals) == 2^level && all(r -> r.dt == h, report.intervals)

    # Independent local errors for the first Euler and Heun branches. The
    # same dominant velocity sets both maxima for these amplitudes and h.
    r = empic_error_effectivity(es, rows; interval = 1, refinements = 3)
    interval = first(report.intervals)
    q = CHARGES[tight]
    gap = abs(q) * AMPLITUDE * OMEGA2 * h^2 / 2
    exact = q * solution(h).u
    euler = maximum(x -> abs(x - exact), interval.low.species[tight].v[2])
    heun = maximum(x -> abs(x - exact), interval.high.species[tight].v[2])
    @assert r.estimated == r.estimated_roles.v
    @assert isapprox(Float64(r.estimated), gap / tol; rtol = 1e-10)
    @assert all(c -> c !== nothing && 3.5 < c < 4.5, r.contraction)
    # Require the detached Richardson reference to recover both analytic
    # effectivities within 0.1% at omega*h <= 0.109 and eight fine substeps.
    eff_low, eff_high = Float64(r.effectivity.low), Float64(r.effectivity.high)
    @assert isapprox(eff_low, gap / euler; rtol = 1e-3)
    @assert isapprox(eff_high, gap / heun; rtol = 1e-3)

    endpoint = solution(DURATION)
    field = maximum(x -> abs(x - endpoint.E), es.Ey)
    velocity = maximum(eachindex(rows)) do i
        maximum(x -> abs(x - CHARGES[i] * endpoint.u), rows[i].v[2])
    end
    errors = (; euler, heun, field, velocity)
    println((; shape, tight, tol, h, errors, eff_low, eff_high, trials = report.costs.trials))
    return errors
end

function main()
    println((; julia = VERSION, cells = CELLS, duration = DURATION, omega2 = OMEGA2))
    for shape in (CIC(), TSC(), PCS()), tight = 1:2
        coarse = run_case(shape, tight, 0)
        for level = 1:2
            fine = run_case(shape, tight, level)
            order = map((a, b) -> log2(a / b), coarse, fine)
            println((; shape, tight, level, order))
            # Local Euler and Heun errors scale as h^2 and h^3. Both
            # physical observables at the common endpoint must be order 2.
            @assert abs(order.euler - 2) < 0.1 && abs(order.heun - 3) < 0.1
            @assert abs(order.field - 2) < 0.2 && abs(order.velocity - 2) < 0.2
            coarse = fine
        end
    end
end

main()
end
