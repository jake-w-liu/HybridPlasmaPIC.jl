# julia --startup-file=no --threads=1 --project=. benchmark/open_hall_induction.jl
module OpenHallInduction
using HybridPlasmaPIC

# The two directions e = (0,1,k) and w = xhat × e have norm squared S.
# The e,w coordinates below are coefficients, not Cartesian components.
const A = 1 / 4
const V = 1 / 4
const UPRIME = 1 / 2
const DPRIME = 1 / 2
const TRANSVERSE = 8 # resolve both harmonics below the Nyquist frequency

function manufactured(n::NTuple{D,Int}) where {D}
    k = D - 2
    S = 1 + k^2
    B, ui, exact = ntuple(_ -> ntuple(_ -> zeros(n), 3), 3)
    density, pressure = zeros(n), zeros(n)
    for I in CartesianIndices(n)
        x = (I[1] - 1) / (n[1] - 1)
        phase = sum(I[j] - 1 for j = 2:D) / TRANSVERSE
        s, c = sincospi(2phase)
        f, fx = sinpi(x)^2, π * sinpi(2x)
        b, bx, bt, bxt = A * f * c, A * fx * c, -A * f * s, -A * fx * s
        d, u = 1 + DPRIME * x, 1 / 2 + UPRIME * x
        density[I] = inv(d)
        pressure[I] = 2 + f * s
        B[2][I], B[3][I] = 1 - k * b, k + b
        ui[1][I], ui[2][I], ui[3][I] = u, V, k * V

        # Analytic -curl E at the sample, with t denoting the phase angle.
        # The b*bt and pressure terms both survive because d = 1/n varies.
        re = -UPRIME + S * (d * bxt + DPRIME * bt)
        rw = -u * bx - UPRIME * b - S * V * bt + DPRIME * (S * b * bt + f * c)
        exact[1][I] = S^2 * d * b
        exact[2][I], exact[3][I] = re - k * rw, k * re + rw
    end
    return (; B, density, ui, pressure, exact)
end

function errors(rate, exact, n)
    m = n[1] - 1
    area = prod(Base.tail(n))
    boundary = interior = 0.0
    for I in CartesianIndices(n), c = 1:3
        squared = abs2(rate[c][I] - exact[c][I])
        if 1 < I[1] < n[1]
            interior += squared
        else
            boundary += squared
        end
    end
    return (
        interior = sqrt(interior / ((m - 1) * area)),
        face = sqrt(boundary / (2area)),
        sbp = sqrt((interior + boundary / 2) / (m * area)),
    )
end

function check_projection(raw, projected, op::MixedShockOperators{D}) where {D}
    # At each face the exact discrete projection deletes only the w modes.
    # Their mean vanishes. Their correction has zero divergence and cannot
    # change the work against B = e there. It must leave every interior row.
    k = D - 2
    distortion = change = 0.0
    for I in CartesianIndices(op.n)
        delta = ntuple(c -> projected[c][I] - raw[c][I], 3)
        if 1 < I[1] < op.n[1]
            distortion = max(distortion, maximum(abs, delta))
        else
            @assert iszero(projected[1][I])
            parallel = delta[2] + k * delta[3]
            transverse = projected[3][I] - k * projected[2][I]
            distortion = max(distortion, abs(parallel), abs(transverse))
            change = max(change, maximum(abs, delta))
        end
    end
    @assert change > op.dx[1]
    div = zeros(op.n)
    mixed_divergence!(div, raw, op)
    raw_div = maximum(abs, div)
    mixed_divergence!(div, projected, op)
    projected_div = maximum(abs, div)
    @assert raw_div < 4096eps(Float64) / op.dx[1]
    # The physical rows undo the dx scaling of the multiplier equations.
    @assert max(distortion, projected_div) < 1e-8
    return (; change, distortion, raw_div, projected_div)
end

function measure(dim, cells)
    n = ntuple(i -> i == 1 ? cells + 1 : TRANSVERSE, dim)
    L = ntuple(i -> i == 1 ? 1.0 : 2π, dim)
    op = MixedShockOperators(n, L)
    physics = HybridModel(EvolvingElectrons(5 / 3))
    (; B, density, ui, pressure, exact) = manufactured(n)
    raw, projected = map(similar, B), map(similar, B)
    result = mixed_hall_rhs!(raw, B, density, ui, physics, op, MixedHallWorkspace(op); pressure)
    report = project_mixed_rate!(
        projected,
        raw,
        B,
        op,
        MixedHallProjectionWorkspace(op);
        rtol = 1e-10,
        maxiter = 1024,
    )
    constraints = check_projection(raw, projected, op)

    # The normal rate uses only resolved angular derivatives.
    tol = 4096eps(Float64)
    @assert maximum(abs, raw[1] .- exact[1]) < tol

    # SBP gives sum(u*f*Dx(f)) = -u'/2 sum(f*average_neighbors(f)).
    # The discrete average product integrates to 1/4 + cos(2πh)/8.
    scale = (dim - 1) * (2π)^(dim - 1)
    factor = A * (DPRIME - A * UPRIME / 2) / 2
    expected = -UPRIME + factor * (1 / 4 + cospi(2 / cells) / 8)
    power = Float64(result.budget.magnetic_power) / scale
    flux = Float64(result.budget.outward_poynting) / scale
    current = Float64(result.budget.current_work) / scale
    @assert abs(power - expected) < tol && abs(flux - UPRIME) < tol
    @assert abs(current + expected + UPRIME) < tol
    power_error = abs(power - (-UPRIME + factor * 3 / 8))
    rates = (raw = errors(raw, exact, n), projected = errors(projected, exact, n))
    iterations = report.solve.iterations
    println((; dim, cells, rates, constraints, iterations, power, flux, current, power_error))
    return (; rates, power_error)
end

function main()
    println((; julia = VERSION, transverse = TRANSVERSE))
    for dim in (2, 3)
        coarse = measure(dim, 16)
        for cells in (32, 64)
            fine = measure(dim, cells)
            power_order = log2(coarse.power_error / fine.power_error)
            @assert abs(power_order - 2) < 0.05
            for stage in keys(fine.rates)
                a, b = coarse.rates[stage], fine.rates[stage]
                order = map((x, y) -> log2(x / y), a, b)
                println((; dim, cells, stage, order, power_order))
                @assert abs(order.interior - 2) < 0.2 && abs(order.face - 1) < 0.2
                @assert abs(order.sbp - 1.5) < 0.25
            end
            coarse = fine
        end
    end
end

main()
end
