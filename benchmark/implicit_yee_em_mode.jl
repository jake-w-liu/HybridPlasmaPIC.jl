# julia --startup-file=no --threads=1 --project=. benchmark/implicit_yee_em_mode.jl
module ImplicitYeeEMMode
using HybridPlasmaPIC

const SPACING = (1.0, 2.0, 0.5)
const WIDTH = (3 / 8, 3 / 2, 1 / 8)
const C = 0.5
const AMPLITUDE = 0.5
const SOLVE_TOL = 512eps(Float64)

# At a node, the interpolant of a checkerboard is 1 - 2|x|/dx over
# the triangular cloud. Its mean |x| is a/3. The same factor enters Jz.
# The transverse magnetic gathers cancel between adjacent half cells.
const S = prod(d -> 1 - 2 * WIDTH[d] / (3 * SPACING[d]), 1:2)
const KX = 2 / SPACING[1]
const KY = 2 / SPACING[2]
const OMEGA = sqrt(C^2 * (KX^2 + KY^2) + S^2)

polarity(i) = iseven(i[1] + i[2]) ? 1 : -1

# Opposite columns cross opposite z seams. Each translated column remains
# a complete lattice, so its z scatter sums to one at each node and edge.
function origin(i, d)
    offset = d == 3 ? (polarity(i) == 1 ? 1 / 32 : 15 / 32) : 0.0
    return (i[d] - 1) * SPACING[d] + offset
end

function setup(::Val{D}) where {D}
    n = ntuple(_ -> 2, D)
    lengths = ntuple(d -> n[d] * SPACING[d], D)
    g = YeeGrid(n, lengths; boundaries = ntuple(_ -> :periodic, D))
    p = ParticleSet{D,Float64}(prod(n); q = -1.0, m = 1.0)
    fill!(p.weight, prod(g.dx))
    for (j, i) in enumerate(CartesianIndices(n)), d = 1:D
        p.x[d][j] = origin(i, d)
    end
    species = [p]
    st = ImplicitYeeEMPICStepper(
        g,
        species;
        shape = ntuple(d -> YeeTriangularCloud(WIDTH[d]), D),
        c = C,
        background_charge = 1.0,
        subcycles = D == 3 ? 2 : 1,
        preconditioner = D == 3 ? :vacuum_maxwell : :identity,
        nonlinear_atol = SOLVE_TOL,
        nonlinear_rtol = 0.0,
    )
    for i in CartesianIndices(n)
        st.fields.E[3][i] = polarity(i) * AMPLITUDE
    end
    init!(st, species)
    return st, species
end

# Ez' = c²(Kx By - Ky Bx) + S v, (Bx, By, v)' = (Ky, -Kx, -S) Ez.
# Both continuous time and midpoint lie on this circle. Subcycling under
# the same macro field gives linear velocity increments and the same drift.
function mode(angle)
    integral = AMPLITUDE * sin(angle) / OMEGA
    e = AMPLITUDE * cos(angle)
    b = (KY * integral, -KX * integral, 0.0)
    v = -S * integral
    shift = -S * (AMPLITUDE - e) / OMEGA^2
    return (; e, b, v, shift)
end

function endpoint_error(st, p, target)
    peak = norm2 = 0.0
    for (j, i) in enumerate(CartesianIndices(st.g.n))
        s = polarity(i)
        for c = 1:3
            de = st.fields.E[c][i] - (c == 3 ? s * target.e : 0.0)
            db = st.fields.B[c][i] - s * target.b[c]
            dv = p.v[c][j] - (c == 3 ? s * target.v : 0.0)
            peak = max(peak, abs(de), abs(db), abs(dv))
            norm2 += de^2 + C^2 * db^2 + dv^2
        end
        for d in eachindex(st.g.n)
            x = origin(i, d) + (d == 3 ? s * target.shift : 0.0)
            dx = rem(p.x[d][j] - x, st.g.L[d], RoundNearest)
            peak = max(peak, abs(dx))
        end
    end
    return peak, sqrt(norm2 / prod(st.g.n))
end

function check_restart(st, species, h)
    restored, dest = setup(Val(3))
    mktempdir() do dir
        path = joinpath(dir, "mode.chk")
        save_checkpoint(path, st, species)
        load_checkpoint!(restored, dest, path)
    end
    for advance in (false, true)
        if advance
            step!(st, species, h)
            step!(restored, dest, h)
        end
        @assert isequal(st.orbit_phase.positions, restored.orbit_phase.positions)
        @assert isequal(only(species).x, only(dest).x) && isequal(only(species).v, only(dest).v)
        @assert isequal(st.fields.E, restored.fields.E) && isequal(st.fields.B, restored.fields.B)
        @assert isequal(st.J, restored.J) && isequal(st.charge_np1, restored.charge_np1)
        for name in fieldnames(typeof(st.last_report))
            @assert isequal(getfield(st.last_report, name), getfield(restored.last_report, name))
        end
    end
end

function measure(dim::Val{D}, steps) where {D}
    st, species = setup(dim)
    h = 1 / steps
    angle = 2 * atan(h * OMEGA / 2)
    volume = prod(st.g.L)
    peak = work_error = constraint = 0.0
    evaluations = 0
    replay = D == 3 && steps == 8
    for k = 1:steps
        if replay && k == steps
            check_restart(st, species, h)
        else
            step!(st, species, h)
        end
        before, after = mode((k - 1) * angle), mode(k * angle)
        peak = max(peak, first(endpoint_error(st, only(species), after)))
        current = -S * (before.v + after.v) / 2
        for i in CartesianIndices(st.g.n), c = 1:3
            value = c == 3 ? polarity(i) * current : 0.0
            peak = max(peak, abs(st.J[c][i] - value))
        end
        r = st.last_report
        evaluations += r.residual_evaluations
        @assert maximum(r.exact_residuals) <= SOLVE_TOL
        @assert r.energy_change == sum(r.defects)
        @assert iszero(r.defects[2]) && iszero(r.curl_adjoint_work)
        gain = volume * (after.v^2 - before.v^2) / 2
        for w in (r.delta_kinetic, -r.delta_field, r.particle_work, r.current_work)
            @assert w > 0
            work_error = max(work_error, abs(Float64(w) - gain))
        end
        diag = implicit_yee_em_diagnostics(st, species)
        @assert iszero(diag.charge) && diag.background_charge == volume
        @assert maximum(abs, st.charge_np1) <= volume * SOLVE_TOL
        constraint = max(constraint, Float64(max(r.continuity, diag.gauss, diag.magnetic_gauss)))
    end
    @assert st.time[] == 1 && st.step[] == steps
    # The midpoint map is an isometry in the (E, cB, v) norm. Allow for
    # both velocity legs, unscaled B, phase integration and endpoint rounding.
    budget = 32 * steps * SOLVE_TOL
    _, error = endpoint_error(st, only(species), mode(OMEGA))
    expected = 2 * AMPLITUDE * abs(sin((OMEGA - steps * angle) / 2))
    println((; D, steps, error, expected, peak, work_error, constraint, evaluations, replay))
    @assert peak <= budget && work_error <= volume * budget
    @assert constraint <= 256eps(Float64) && abs(error - expected) <= budget
    return error
end

for dim in (Val(2), Val(3))
    errors = map(n -> measure(dim, n), (2, 4, 8))
    orders = ntuple(i -> log2(errors[i] / errors[i+1]), 2)
    println((; dim, orders))
    # For x = h*OMEGA/2, x² <= 89/1024. Alternating atan bounds place
    # the phase lag within [1-3x²/5,1] of the leading O(h²) term.
    @assert all(order -> abs(order - 2) < 0.1, orders)
end
end
