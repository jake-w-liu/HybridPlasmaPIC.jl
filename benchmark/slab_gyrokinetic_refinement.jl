# Independent spatial and phase-space limits for the full-f slab field.
# julia --startup-file=no --threads=1 --project=. benchmark/slab_gyrokinetic_refinement.jl
module SlabGyrokineticRefinement
using HybridPlasmaPIC

const BOX = (3.0, 8.0, 3.0)
const KY = 2π / BOX[2]
const AMPLITUDE = 1 / 8
const TOL = 4096eps(Float64) # up to 64 angular samples and 27 TSC products per point

# The y mode has unit background, unit polarization and unit electron
# response. Integrate the measured charge and potential against the original
# wave independently so a change to either side of the solve is visible.
function measure(kind, level)
    ny = kind === :mesh ? level : 8
    samples = kind in (:markers, :velocity) ? level : 1
    nring = kind === :ring ? level : 16
    g = FourierGrid((3, ny, 3), BOX)
    dy = BOX[2] / ny
    pop = GyrocentreSet{Float64}(prod(g.n) * samples)
    p = 0
    for I in CartesianIndices(g.n), s = 1:samples
        p += 1
        midpoint = (s - 0.5) / samples
        y = I[2] - 1 + (kind === :markers ? midpoint - 0.5 : 0.0)
        pop.X[1][p] = I[1] - 1
        pop.X[2][p] = mod(y * dy, BOX[2])
        pop.X[3][p] = I[3] - 1
        pop.weight[p] = dy * (1 + AMPLITUDE * cospi(2y / ny)) / samples
        radius = if kind === :mesh
            inv(KY)
        elseif kind === :ring
            dy / sqrt(2)
        elseif kind === :velocity
            pop.vpar[p] = 2midpoint - 1
            dy * (1 / 8 + midpoint / 4)
        elseif kind === :markers
            0.0
        else
            error("Unknown refinement $kind")
        end
        pop.mu[p] = radius^2 / 2
    end
    rows = [pop]
    st = SlabGyrokineticPIC(g, rows; B0 = 1, Te = 1, nring)
    init!(st, rows)
    d = slab_gyrokinetic_diagnostics(st, rows)
    @assert d.range_resolved && d.last_field.residual <= d.last_field.tolerance
    @assert abs(Float64(only(d.number)) / prod(BOX) - 1) <= TOL
    @assert abs(d.parallel_momentum) / prod(BOX) <= TOL
    basis = [cospi(2 * (I[2] - 1) / ny) for I in CartesianIndices(g.n)]
    norm = AMPLITUDE * sum(abs2, basis)
    charge = sum((st.rho_gc .- 1) .* basis) / norm
    field = (1 + KY^2) * sum(st.phi .* basis) / norm
    @assert abs(charge - field) <= TOL
    @assert maximum(abs, st.rho_gc .- 1 .- (AMPLITUDE * charge) .* basis) <= TOL
    @assert maximum(abs, st.phi .- (AMPLITUDE * field / (1 + KY^2)) .* basis) <= TOL
    if kind === :velocity
        # The midpoint rule on [-1,1] integrates v² with bias -1/(3N²).
        parallel = d.energy.parallel / prod(BOX)
        @assert abs(parallel - (1 - inv(samples^2)) / 6) <= TOL
    end
    return (; charge, field)
end

function campaign(kind, levels, exact, order, limit)
    previous = nothing
    for level in levels
        response = measure(kind, level)
        errors = map(value -> abs(value - exact), response)
        @assert all(e -> isfinite(e) && e > 0, errors)
        observed = previous === nothing ? nothing : map((a, b) -> log2(a / b), previous, errors)
        println((; kind, level, response, exact, errors, observed))
        if observed !== nothing
            @assert all(p -> abs(p - order) < 0.5, observed)
        end
        level == last(levels) && @assert maximum(errors) < limit
        previous = errors
    end
end

function main()
    println((; julia = VERSION, box = BOX, ky = KY))
    # J0(1) by its convergent power series. The first omitted term bounds
    # the remaining alternating tail by less than 1e-17.
    term = bessel = 1.0
    for j = 1:10
        term *= -1 / (4j^2)
        bessel += term
    end
    campaign(:mesh, (8, 16, 32), bessel, 2, (2π / 32)^2 / 8)

    # Fourier transform of the quadratic B-spline integrated over each
    # cell, at the first nonzero mode on the fixed eight-cell mesh.
    campaign(:markers, (2, 4, 8), sinc(1 / 8)^3, 4, 1e-6)

    c = cospi(1 / 4)
    at_node = (3 + c) / 4
    # For r in [1/8,3/8] cells all angles use the central TSC polynomial.
    mean_square = ((1 / 8)^2 + (1 / 8) * (3 / 8) + (3 / 8)^2) / 3
    velocity = at_node + (c - 1) * mean_square / 2
    campaign(:velocity, (2, 4, 8), velocity, 2, 1.3e-5)

    # With r = 1/sqrt(2) cells, the ring crosses TSC knots at odd multiples
    # of π/4. Integrate both polynomial pieces over angle before comparison.
    ring = at_node + (c - 1) / 4 + (1 - c)^2 * (π - 3) / (4π)
    campaign(:ring, (16, 32, 64), ring, 4, 2e-8)
end

main()
end
