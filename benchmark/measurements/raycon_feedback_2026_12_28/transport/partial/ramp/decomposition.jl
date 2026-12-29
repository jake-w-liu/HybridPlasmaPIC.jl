using HybridPlasmaPIC, Test, Serialization, LinearAlgebra
@assert VERSION == v"1.13.5" &&
        Threads.nthreads() == BLAS.get_num_threads() == 1 &&
        startswith(pathof(HybridPlasmaPIC), pwd())
@show VERSION Threads.nthreads() BLAS.get_num_threads() pathof(HybridPlasmaPIC)
const tag = only(ARGS)
const out = ENV["RAYCON_STUDY"]
const tau = 1 / 8192
const sizes = (2, 4, 8, 16)
const full, eonly, ion, passive = map(
    g -> deserialize(joinpath(out, tag * "-" * g * ".bin")),
    ("full", "electron", "ion", "passive"),
)
function predictor(sample, pop, dose = first(sample.doses))
    # Shape and density as in dual.jl. Direct Cartesian gradient in (r,theta,Phi)
    # for unshifted elliptical cross sections, and direct Fourier series for theta.
    # Do not call any production operators or deposition/gather routines.
    di = sqrt((2 * 1.6726e-27) / (4e-7pi * 1e20 * (1 - 0.9 * 0.4^2) * (1.6022e-19)^2))
    nr, nt, np = size(sample.density)
    @assert (nr, nt, np) == (3, 7, 3)
    p = sample.start[pop]
    @assert p.q == p.m
    dr = 0.1 / (di * (nr - 1))
    D = (sample.gamma - 1) .* dose[:, :, 1]
    F = zeros(nr, nt, np, 3)
    for I in CartesianIndices(sample.density)
        i, j, k = Tuple(I)
        low = max(1, i - 1)
        high = min(nr, i + 1)
        radial = (D[high, j] - D[low, j]) / ((high - low) * dr)
        theta = -2 / nt * sum(a * sinpi(2a * (j - l) / nt) * D[i, l] for a = 1:nt÷2, l = 1:nt)
        r = 0.04 / di + (i - 1) * dr
        s, c = sincospi(2(j - 1) / nt)
        R = radial * c - theta * s / r
        Z = (radial * s + theta * c / r) / 1.5
        st, ct = sincospi(2(k - 1) / np)
        F[i, j, k, :] .= -[R * ct, R * st, Z] ./ sample.density[I]
    end
    # CIC by tensor product of hats with wrapped angles.
    response = zeros(length(p.weight), 3)
    for a in eachindex(p.weight), I in CartesianIndices(sample.density)
        i, j, k = Tuple(I)
        drad = p.x[1][a] / dr - (i - 1)
        dth = p.x[2][a] - (j - 1) / nt
        dph = p.x[3][a] - (k - 1) / np
        w =
            max(0, 1 - abs(drad)) *
            max(0, 1 - nt * abs(dth - round(dth))) *
            max(0, 1 - np * abs(dph - round(dph)))
        for c = 1:3
            response[a, c] += w * F[i, j, k, c]
        end
    end
    return vec(response)
end
function impulse(run, pop)
    # Frozen opening maps, frozen force near opening. Continuous gain g(t)
    # equals t/tau for t<tau, 1 after. Trapezoidal pressure impulse bias
    # at fixed map contributes (g_end-g_start)*h^2/12 per ramp interval.
    n = length(run.doses)
    h = 2tau / n
    exact = zeros(length(run.dvel))
    excess = zero(exact)
    for k = 1:n
        force = predictor(run, pop, run.doses[k])
        s = (k - 1) * h
        g0 = min(s / tau, 1.0)
        g1 = min((s + h) / tau, 1.0)
        total = h * (g0 + g1) / 2
        linear = h * total / 2
        bias = (g1 - g0) * h^2 / 12
        excess .+= bias .* force
        exact .+= ((2tau - s - h) * total + linear - bias) .* force
    end
    return (; exact, excess)
end
function differences(runs, field)
    ntuple(j -> getproperty(runs[j+1], field) - getproperty(runs[j], field), 3)
end
cosine(a, b) = dot(a, b) / (norm(a) * norm(b))
function study(field, pop)
    impulses = map(r -> impulse(r, pop), eonly)
    dq = differences(impulses, :exact)
    ds = differences(impulses, :excess)
    dv = differences(full, field)
    de = differences(eonly, field)
    di = map(-, dv, de)
    dk = map(-, differences(ion, field), differences(passive, field))
    freeze = predictor(first(full), pop)
    for j = 1:3
        h = 2tau / sizes[j]
        ramp = -(h^2 / 16) .* freeze
        residual = norm(de[j] - ramp)
        predicted = tag == "baseline" ? ds[j] + dq[j] : dq[j]
        total = dv[j]
        # Numerical double-vector is the observable itself. Simpson's integral
        # multiplies h^3 times a constant pressure curvature.
        println((;
            field,
            j,
            total = norm(total),
            electron = norm(de[j]),
            isolated = norm(di[j]),
            no_electrons = norm(dk[j]),
            cross = cosine(de[j], di[j]),
            frozen = norm(ramp),
            correlation = cosine(ramp, de[j]),
            exact_forcing = norm(dq[j]),
            constant_forcing = norm(ds[j]),
            residual,
            modeled = norm(predicted),
            misfit = norm(de[j] - predicted),
            total_predicted = norm(predicted + di[j]),
            remaining_ratio = norm(de[j] - predicted) / norm(de[j]),
        ))
    end
    estimate = map(j -> norm(dq[j] + di[j]), 1:3)
    println((;
        field,
        smooth_response = estimate,
        rate_after_removing_mean_bias = log2(estimate[1] / estimate[3]) / 2,
    ))
end
for (field, pop) in ((:hevel, 2), (:dvel, 1))
    study(field, pop)
end
