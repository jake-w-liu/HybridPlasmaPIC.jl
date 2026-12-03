# The column for (basis j, collocation row i) stores the normal-velocity
# average of B_j[x(-τ)]. Rows are built one at a time; no (time,x,v,...) tensor.
struct _PopulationTable
    sn::Float64
    table::Matrix{Float64}
    factor::Vector{Float64}
end

struct LayerResponse
    ell::Float64
    a::Float64
    family::MatchedFamily
    basis::_Splines
    B::Matrix{Float64}
    static::Matrix{Float64}
    rowscale::Vector{Float64}
    tables::Vector{_PopulationTable}
    t::Vector{Float64}
    tw::Vector{Float64}
    normalization::Vector{Float64}
    anchor::Int
    nv::Int
    table_bytes::Int

    function LayerResponse(
        ell::Float64,
        a::Float64,
        family::MatchedFamily,
        basis::_Splines,
        B::Matrix{Float64},
        static::Matrix{Float64},
        rowscale::Vector{Float64},
        tables::Vector{_PopulationTable},
        t::Vector{Float64},
        tw::Vector{Float64},
        normalization::Vector{Float64},
        anchor::Int,
        nv::Int,
        table_bytes::Int,
    )
        return new(
            ell,
            a,
            family,
            basis,
            B,
            static,
            rowscale,
            tables,
            t,
            tw,
            normalization,
            anchor,
            nv,
            table_bytes,
        )
    end
end

# Each Greville point supplies a row, including the two vacuum Robin rows.
# B and P are always n×n, not a concatenation whose rank depends on the input.
function _collocation(b::_Splines, a::Float64)
    n = length(b.x)
    B, P = Matrix{Float64}(undef, n, n), Matrix{Float64}(undef, n, n)
    for (i, x) in enumerate(b.x)
        row = _basis(b, x)
        B[i, :] = row
        P[i, :] = if i == 1
            _basis(b, x, 1) .- a .* row
        elseif i == n
            _basis(b, x, 1) .+ a .* row
        else
            _basis(b, x, 2) .- a^2 .* row
        end
    end
    return B, P
end

# A bucket finds the first plausible interval; only the handful of knots in
# that bucket need a search. A continuation uses the edge value (one active
# clamped spline), never a cubic extrapolation.
function _orbittable(b, a, ell, q, sn)
    n, nt = length(b.x), length(q.t)
    K = zeros(nt, n * n)
    left, right = first(b.edges), last(b.edges)
    buckets = max(256, 16n)
    scale = buckets / (right - left)
    # The bin edges are only a hint: correct roundoff on *both* sides below.
    lookup =
        [clamp(searchsortedlast(b.edges, left + j / scale), 1, length(b.spans)) for j = 0:buckets]
    @inbounds for (i, x) in enumerate(b.x)
        # Robin rows have no kinetic term.
        i in (1, n) && continue
        offset = n * (i - 1)
        for iv in eachindex(q.v)
            v, w = sn * q.v[iv], q.vw[iv]
            r = _orbit(x, v, ell)
            for it in eachindex(q.t)
                t = q.t[it]
                y = _past(r, t, ell)
                if y <= left
                    K[it, offset+1] += w * exp(a * (y - left))
                elseif y >= right
                    K[it, offset+n] += w * exp(-a * (y - right))
                else
                    s = lookup[1+floor(Int, (y - left) * scale)]
                    while b.edges[s] > y
                        s -= 1
                    end
                    while b.edges[s+1] <= y
                        s += 1
                    end
                    N = _weights(b.spans[s], y)
                    for j = 1:4
                        K[it, offset+s+j-1] += w * N[j]
                    end
                end
            end
        end
    end
    return K
end

"""
    build_layer(ell; family=MatchedFamily(), kabs=0.1, h=0.06, wall_points=10, ...)

Build the frequency-independent orbit averages for both signs of `k` and the matched
factorized control. The finite-domain cubic B-spline Poisson operator uses vacuum Robin
conditions at both ends. `max_table_bytes` is a checked limit on **all** retained Float64
orbit tables, not a per-table limit. Build one resolution/width at a time.
"""
function build_layer(
    ell::Real;
    family::MatchedFamily = MatchedFamily(),
    kabs::Real = 0.1,
    h::Real = 0.06,
    wall_points::Int = 10,
    tail::Real = 7.0,
    left_potential::Real = 45.0,
    time_order::Int = 4,
    time_scale::Real = 0.75,
    velocity_order::Int = 20,
    time_cutoff::Real = 9.0,
    velocity_cutoff::Real = 8.5,
    max_table_bytes::Int = 2_500_000_000,
)
    ell, a, h, tail, left_potential, time_scale, time_cutoff, velocity_cutoff =
        Float64.((ell, kabs, h, tail, left_potential, time_scale, time_cutoff, velocity_cutoff))
    all(isfinite, (ell, a, h, tail, left_potential, time_scale, time_cutoff, velocity_cutoff)) &&
        ell >= 0 &&
        a > 0 &&
        h > 0 &&
        wall_points >= 2 &&
        tail > 1 &&
        left_potential > 1 &&
        time_scale > 0 &&
        time_cutoff > 0 &&
        velocity_cutoff > 0 &&
        max_table_bytes > 0 || throw(ArgumentError("invalid layer or discretization parameters"))
    2 <= time_order <= 128 && 2 <= velocity_order <= 128 ||
        throw(ArgumentError("composite GL orders must be in 2:128"))
    ell < tail / a && isfinite(tail / a) ||
        throw(ArgumentError("normalization point must lie inside finite plasma domain"))
    edges = _breaks(a, ell, h, wall_points, tail, left_potential)
    s = sqrt(1 - family.U^2)
    q = _quadrature(a, s, time_order, time_scale, velocity_order, time_cutoff, velocity_cutoff)
    n = length(edges) + 2
    pops = _populations(family)
    sns = unique(last.(pops))
    bytes = big(sizeof(Float64)) * length(sns) * n^2 * length(q.t)
    bytes <= max_table_bytes ||
        throw(ArgumentError("orbit tables require $bytes bytes; limit $max_table_bytes"))
    b = _splines(edges)
    B, P = _collocation(b, a)
    rowscale = 1 ./ max.(vec(maximum(abs, P; dims = 2)), 1.0)
    static = rowscale .* P
    V = ell == 0 ? zeros(n) : exp.(-b.x ./ ell)
    tables = _PopulationTable[]
    for sn in sns
        # Weight independent of propagation direction or tangential drift.
        weight = sum(w for (w, _, sigma) in pops if sigma == sn)
        factor = rowscale .* exp.(-V ./ sn^2)
        factor[1] = factor[end] = 0.0 # preserve the two Robin rows, including the local term
        static .-= ((weight / sn^2) .* factor) .* B
        push!(tables, _PopulationTable(sn, _orbittable(b, a, ell, q, sn), factor))
    end
    anchor = clamp(argmin(abs.(b.x .- ell)), 2, n - 1)
    return LayerResponse(
        ell,
        a,
        family,
        b,
        B,
        static,
        rowscale,
        tables,
        q.t,
        q.tw,
        _basis(b, ell),
        anchor,
        length(q.v),
        Int(bytes),
    )
end

# Eq. (softresponse), after integration by parts along the *normal* orbit and
# analytic tangential Gaussian average. The local n_j φ/T_j term is in static.
@inline function _timeweight(t, Ω, k2, s2, T)
    return (-im * Ω / T + k2 * t * (1 - s2 / T)) * exp(-im * Ω * t - (k2 * s2 / 2) * t^2)
end

function _family(m, control)
    f = m.family
    return control ? MatchedFamily(p = f.p, d = f.d, U = f.U, alpha = 0) : f
end

function _operator(m::LayerResponse, omega, direction::Int, control::Bool)
    direction in (-1, 1) || throw(ArgumentError("direction must be ±1"))
    ω = ComplexF64(omega)
    isfinite(ω) || throw(ArgumentError("nonfinite frequency"))
    k = direction * m.a
    pops = _populations(_family(m, control))
    s2 = 1 - m.family.U^2
    n, nt = length(m.basis.x), length(m.t)
    A = complex.(m.static)
    weights, dynamic = zeros(nt, 2), zeros(n * n, 2)
    for tab in m.tables
        fill!(weights, 0.0)
        for (w, u, sn) in pops
            sn == tab.sn || continue
            @inbounds for it in eachindex(m.t)
                kw = (w * m.tw[it]) * _timeweight(m.t[it], ω - k * u, k^2, s2, sn^2)
                weights[it, 1] += real(kw)
                weights[it, 2] += imag(kw)
            end
        end
        all(isfinite, weights) || throw(DomainError(ω, "nonfinite causal time integral"))
        mul!(dynamic, transpose(tab.table), weights)
        @inbounds for i = 1:n, j = 1:n
            ij = (i - 1) * n + j
            A[i, j] -= tab.factor[i] * complex(dynamic[ij, 1], dynamic[ij, 2])
        end
    end
    return A
end

function _bordered(m, ω, direction, control)
    A = _operator(m, ω, direction, control)
    F = copy(A)
    F[m.anchor, :] = m.normalization
    rhs = zeros(ComplexF64, size(F, 1))
    rhs[m.anchor] = 1.0
    c = ldiv!(lu!(F), rhs)
    # The dropped equation is bilinear, NOT a Hermitian dot product.
    residual = transpose(view(A, m.anchor, :)) * c
    defect = A * c
    err = norm(defect) / (norm(A) * norm(c))
    # With very small wall knots a factor ∝ Δx² erases the physical scale
    # of the dropped equation. Certify the original units as well as the
    # backward error; check *every* row, not just the anchor.
    unscaled = maximum(abs.(defect) ./ m.rowscale)
    isfinite(residual) && isfinite(err) && isfinite(unscaled) ||
        error("nonfinite bordered system at ω=$ω")
    return (; residual, err, unscaled, c)
end

"""
    layer_pole(model, direction; control=false, guess=1/sqrt(2)+model.a, maxiter=30)

Solve the complex bordered homogeneous system by secant iteration. Normalize φ(ℓ)=1.
Acceptance requires a small frequency update, bordered residual and full backward error;
also reject a maximum absolute defect above 3e-6 in the unscaled Poisson/Robin equations
with φ(ℓ)=1. Return complex coefficients and collocated potential. Damping is not assumed.
"""
function layer_pole(
    m::LayerResponse,
    direction::Int;
    control::Bool = false,
    guess::Number = inv(sqrt(2.0)) + m.a,
    maxiter::Int = 30,
)
    maxiter >= 1 || throw(ArgumentError("maxiter must be positive"))
    oldω = ComplexF64(guess)
    oldr = _bordered(m, oldω, direction, control).residual
    ω = oldω + 1e-3 * (1 + abs(oldω))
    for iter = 1:maxiter
        sol = _bordered(m, ω, direction, control)
        den = sol.residual - oldr
        iszero(den) &&
            !iszero(sol.residual) &&
            error("secant stagnated at ω=$ω residual=$(sol.residual)")
        step = iszero(sol.residual) ? zero(ω) : sol.residual * (ω - oldω) / den
        if abs(step) <= 1e-10 * (1 + abs(ω)) && abs(sol.residual) <= 1e-9 && sol.err <= 1e-10
            sol.unscaled <= 3e-6 || error(
                "unresolved unscaled layer equations: ell=$(m.ell) sign=$direction ω=$ω max defect=$(sol.unscaled)",
            )
            return (;
                omega = ω,
                residual = sol.residual,
                equation_error = sol.err,
                unscaled_error = sol.unscaled,
                update = abs(step),
                coefficients = sol.c,
                phi = m.B * sol.c,
                evaluations = 1 + iter,
            )
        end
        isfinite(step) || error("nonfinite step at ω=$ω residual=$(sol.residual)")
        oldω, oldr, ω = ω, sol.residual, ω - step
    end
    error(
        "layer pole did not converge: ell=$(m.ell) sign=$direction control=$control last ω=$oldω residual=$oldr",
    )
end
