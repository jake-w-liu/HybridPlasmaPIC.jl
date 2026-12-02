"""P2 finite-lead, six-field initial-value experiment. No eigenfrequency, operator
file, or initial particle/field snapshot is an input to `pulse_model`."""
module TPSOpenPulse
using LinearAlgebra
using ..TPSOpenKinetics: TPSOpenKinetics as K
using ..TPSTrapped: TPSTrapped as T

# Reflection signs for polar E and axial B, ordered Ex,Ey,Ez,Bx,By,Bz.
const REFLECTION = (-1, 1, 1, 1, -1, -1)

"""Construct the finite uniform leads and common sine-squared perturbation damping.
A lead length off the cell lattice is rejected instead of silently rounded."""
function lead_mesh(n; lead = 60.0, buffer = 24.0, ramp = 32.0, damping = 0.5)
    n >= 2 &&
        iseven(n) &&
        all(isfinite, (lead, buffer, ramp, damping)) &&
        lead > 0 &&
        buffer >= 0 &&
        ramp > 0 &&
        buffer + ramp <= lead &&
        damping >= 0 || throw(ArgumentError("invalid symmetric lead or damping profile"))
    dx = 32 / n
    extra = round(Int, lead / dx)
    extra >= 1 && isapprox(extra * dx, lead; atol = 1e-12, rtol = 0) ||
        throw(ArgumentError("lead must contain an integer number of source cells"))
    nt = n + 2extra
    span = nt * dx
    x = [(i - (nt + 1) / 2) * dx for i = 1:nt]
    sigma = [damping * sinpi(clamp((abs(a) - 16 - buffer) / (2ramp), 0.0, 0.5))^2 for a in x]
    return (; nt, n, extra, span, dx, x, sigma)
end

# Preserve potential, passing, plateau and cold amplitudes exactly in the ablation.
function pulse_source(energetic::Bool)
    a = T.reference_source()
    return energetic ? a : T.Source(a.corrugation, a.core_density, 0.0, a.atol)
end

function _extended(g, mesh, sub, geometry_order)
    e, _ = K._mesh(g.src, g.n, sub)
    # Uniform leads use the same subcell spacing; avoid duplicating either face.
    ext = collect(range(16, mesh.span / 2; length = mesh.extra * sub + 1))[2:end]
    edges = vcat(-reverse(ext), e, ext)
    q = K.LegendreRule(geometry_order)
    pa = K._passing_mesh(
        g.src,
        mesh.nt,
        g.ds,
        g.phase.d,
        edges,
        g.velocities,
        q,
        K._antiderivative(q);
        span = mesh.span,
    )
    tr = [
        K.OrbitLegs(
            true,
            o.h,
            o.weight,
            o.width,
            [c == 0 ? 0 : c + mesh.extra for c in o.cell],
            o.u0,
            o.ux,
        ) for o in g.trapped
    ]
    return K.OrbitModel(
        mesh.nt,
        g.ds,
        g.phase,
        g.src,
        tr,
        pa,
        g.velocities,
        g.weights,
        g.beta,
        g.vectors,
        g.vertices,
    )
end

# Return (output cell, input cell, component block) entries of the six-field
# Maxwell generator. Zero remote incoming characteristics are supplied by the
# same upwind flux as internal interfaces, with no exterior ghost contribution.
function _maxwell_blocks(f, mesh, d; ky = 0.35)
    rr = sqrt.((2 .* (0:d-1) .+ 1) ./ mesh.dx)
    ll = rr .* (-1.0) .^ (0:d-1)
    volume = [i > j && isodd(i - j) ? 2rr[i] * rr[j] : 0.0 for i = 1:d, j = 1:d]
    central = (rr * rr' - ll * ll') / 2 - volume
    penalty = (rr * rr' + ll * ll') / 2
    eye = Matrix{ComplexF64}(I, d, d)
    for c = 1:mesh.nt
        for (a, b, v) in ((2, 6, 1), (6, 2, 1), (3, 5, -1), (5, 3, -1))
            f(c, c, a, b, -v * central)
            c < mesh.nt && f(c, c + 1, a, b, -v * (rr * ll') / 2)
            c > 1 && f(c, c - 1, a, b, v * (ll * rr') / 2)
            f(c, c, a, a, -penalty)
            c < mesh.nt && f(c, c + 1, a, a, (rr * ll') / 2)
            c > 1 && f(c, c - 1, a, a, (ll * rr') / 2)
        end
        for (a, b, v) in ((1, 6, 1), (6, 1, 1), (3, 4, -1), (4, 3, -1))
            f(c, c, a, b, (im * ky * v) * eye)
        end
        if mesh.sigma[c] != 0
            for a = 1:6
                f(c, c, a, a, -mesh.sigma[c] * eye)
            end
        end
    end
end

function _sector(nt, d, p)
    p in (-1, 1) && iseven(nt) || throw(ArgumentError("invalid field reflection sector"))
    l = Int[]
    r = Int[]
    v = Float64[]
    for a = 1:6, c = 1:nt÷2, k = 1:d
        push!(l, ((a - 1) * nt + c - 1) * d + k)
        push!(r, ((a - 1) * nt + nt - c) * d + k)
        push!(v, p * REFLECTION[a] * (-1)^(k - 1))
    end
    return (; l, r, v)
end

"""Orthonormal six-field parity fold of full-domain (or source-only) snapshots."""
function fold(field::AbstractVecOrMat, n, d, parity)
    size(field, 1) == 6n * d || throw(DimensionMismatch("six component-major fields required"))
    P = _sector(n, d, parity)
    return (field[P.l, :] .+ P.v .* field[P.r, :]) ./ sqrt(2)
end

# Orthogonal projection of the physical pulse, NOT a mode or field from disk.
function initial_field(mesh, d; parity = 0)
    parity in (-1, 0, 1) || throw(ArgumentError("invalid pulse parity"))
    q = K.LegendreRule(max(32, 2d + 8))
    m = mesh.nt * d
    basis = K._legendre(q.x, d) .* transpose(sqrt.((2 .* (0:d-1) .+ 1) ./ mesh.dx))
    field = zeros(ComplexF64, 6m)
    for (c, x0) in enumerate(mesh.x)
        x = x0 .+ mesh.dx / 2 .* q.x
        field[5m+(c-1)*d+1:5m+c*d] =
            1e-10 * (mesh.dx / 2) * (basis' * (q.w .* cos.(3x) .* exp.(-(x .- 0.7) .^ 2 ./ 8)))
    end
    if !iszero(parity)
        P = _sector(mesh.nt, d, parity)
        left = (field[P.l] + P.v .* field[P.r]) / 2
        field[P.l] = left
        field[P.r] = P.v .* left
    end
    return field
end
include("tps_open_pulse_states.jl")
include("tps_open_pulse_evolution.jl")
include("tps_open_pulse_weak.jl")
include("tps_open_pulse_dmd.jl")
end # module
