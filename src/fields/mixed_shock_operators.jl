# Specific SBP-x / periodic-transverse operators. No advancing shock state.

"""
    MixedShockOperators(n, L)

Cached D2/3 CPU Float32/64 operators: SBP-(2,1) in x, registered
SpectralOperators Fourier derivatives transversely. All vector fields have three
components. Work/metadata are private, mutable and single-caller; use a separate
operator per concurrent task. Public operations stage outputs before publication.
Storage checks use Base.mightalias; callers must supply Arrays whose overlap it
reports. See `docs/MIXED_HALL_OPERATORS.md` for the qualified range/FFT contract.
"""
struct MixedShockOperators{D,T,F,P}
    n::NTuple{D,Int}
    L::NTuple{D,T}
    dx::NTuple{D,T}
    sbp::SBP1D{T}
    coordinates::NTuple{D,Vector{T}}
    transverse::F
    packed::P
    differentiated::P
    stage::NTuple{3,Array{T,D}}
    temp::Array{T,D}
    weighted::Array{T,D}
end

function _mixed_mode(::Type{T}) where {T}
    T in (Float32, Float64) || throw(ArgumentError("mixed operators require Float32 or Float64"))
    rounding(T) === RoundNearest && !get_zero_subnormals() ||
        throw(ArgumentError("mixed operators require nearest rounding and gradual underflow"))
    return nothing
end

function _mixed_count(n)
    count = 1
    for size in n
        count = Base.Checked.checked_mul(count, size)
    end
    return count
end

function MixedShockOperators(
    n::NTuple{D,Integer},
    L::NTuple{D,T},
) where {D,T<:Union{Float32,Float64}}
    D in (2, 3) || throw(ArgumentError("mixed operators require two or three spatial dimensions"))
    _mixed_mode(T)
    nn = ntuple(d -> _require_positive_intlike("n[$d]", n[d]), Val(D))
    nn[1] >= 3 || throw(ArgumentError("mixed SBP x needs at least three nodes"))
    lengths = ntuple(d -> _require_finite_positive_real("L[$d]", L[d], T), Val(D))
    count = _mixed_count(nn)
    sbp = SBP1D(nn[1], lengths[1])
    dx = ntuple(d -> d == 1 ? sbp.dx : lengths[d] / nn[d], Val(D))
    all(h -> isfinite(h) && h > zero(T), dx) ||
        throw(ArgumentError("mixed spacings must be positive and finite"))
    sbp.dx >= floatmin(T) && sbp.dx / T(2) >= floatmin(T) && isfinite(T(2) * sbp.dx) ||
        throw(ArgumentError("mixed SBP dx and half dx must be normal, and twice dx finite"))
    coordinates = ntuple(Val(D)) do d
        d == 1 ? collect(range(zero(T), lengths[d]; length = nn[d])) :
        [(i - 1) * lengths[d] / nn[d] for i = 1:nn[d]]
    end
    all(a -> all(isfinite, a), coordinates) ||
        throw(ArgumentError("mixed coordinates must be finite"))
    transverse =
        ntuple(i -> FourierDerivYWorkspace(count ÷ nn[i+1], nn[i+1], lengths[i+1]), Val(D - 1))
    packed = ntuple(i -> zeros(T, count ÷ nn[i+1], nn[i+1]), Val(D - 1))
    differentiated = map(a -> similar(a), packed)
    A() = zeros(T, nn)
    op = MixedShockOperators(
        nn,
        lengths,
        dx,
        sbp,
        coordinates,
        transverse,
        packed,
        differentiated,
        (A(), A(), A()),
        A(),
        A(),
    )
    _mixed_storage(op)
    return op
end

_mixed_operator_arrays(op) = (
    op.coordinates...,
    op.sbp.H,
    (w.ky for w in op.transverse)...,
    (w.cbuf for w in op.transverse)...,
    op.packed...,
    op.differentiated...,
    op.stage...,
    op.temp,
    op.weighted,
)

# `Base.mightalias` compares the data identities of two arrays. One pass over the
# identities of all arrays finds the same conflicts without comparing every pair.
# Empty arrays share one data identity but no data, so only the same array conflicts.
function _mixed_noalias(arrays, context)
    seen = Set{UInt}()
    for a in arrays
        identities = isempty(a) ? (objectid(a),) : Base.dataids(a)
        any(in(seen), identities) &&
            throw(ArgumentError("$context storage roles must be independent"))
        union!(seen, identities)
    end
    return nothing
end

function _mixed_array(a, op::MixedShockOperators{D,T}, context; finite = false) where {D,T}
    a isa Array{T,D} || throw(ArgumentError("$context requires ordinary $D-D Array{$T} storage"))
    size(a) == op.n || throw(DimensionMismatch("$context shape must be $(op.n)"))
    axes(a) == map(Base.OneTo, op.n) || throw(DimensionMismatch("$context requires one-based axes"))
    finite && _mixed_finite(a, context)
    return nothing
end

function _mixed_finite(a, context)
    all(isfinite, a) || throw(
        ArgumentError(
            "$context crosses a finite materialized mixed-operator boundary; later scaling is unsupported",
        ),
    )
    return nothing
end

function _mixed_storage(op::MixedShockOperators{D,T}) where {D,T}
    _mixed_mode(T)
    D in (2, 3) && op.n[1] >= 3 && all(>(0), op.n) || throw(ArgumentError("invalid mixed geometry"))
    count = _mixed_count(op.n)
    all(x -> isfinite(x) && x > zero(T), op.L) || throw(ArgumentError("invalid mixed lengths"))
    expected_dx = ntuple(d -> op.L[d] / (d == 1 ? op.n[1] - 1 : op.n[d]), Val(D))
    all(h -> isfinite(h) && h > zero(T), op.dx) ||
        throw(ArgumentError("mixed spacings must be positive and finite"))
    op.dx == expected_dx && op.sbp.n == op.n[1] && op.sbp.dx == op.dx[1] ||
        throw(ArgumentError("mixed spacing cache does not match geometry"))
    dx = op.dx[1]
    dx >= floatmin(T) && dx / T(2) >= floatmin(T) && isfinite(T(2) * dx) && isfinite(one(T) / dx) ||
        throw(ArgumentError("invalid mixed SBP coefficients"))
    length(op.sbp.H) == op.n[1] || throw(DimensionMismatch("mixed SBP norm shape changed"))
    for i = 1:op.n[1]
        op.sbp.H[i] == (i == 1 || i == op.n[1] ? dx / T(2) : dx) ||
            throw(ArgumentError("mixed SBP norm cache changed"))
    end
    for d = 1:D
        length(op.coordinates[d]) == op.n[d] ||
            throw(DimensionMismatch("mixed coordinate shape changed"))
        expected = d == 1 ? range(zero(T), op.L[d]; length = op.n[d]) : nothing
        for i = 1:op.n[d]
            x = d == 1 ? expected[i] : (i - 1) * op.L[d] / op.n[d]
            isfinite(x) && op.coordinates[d][i] == x ||
                throw(ArgumentError("mixed coordinates changed"))
        end
    end
    length(op.transverse) == D - 1 &&
        length(op.packed) == D - 1 &&
        length(op.differentiated) == D - 1 ||
        throw(DimensionMismatch("mixed transverse workspace count changed"))
    for d = 2:D
        w = op.transverse[d-1]
        dims = (count ÷ op.n[d], op.n[d])
        (w.nx, w.ny) == dims &&
            w.Ly == op.L[d] &&
            size(w.cbuf) == dims &&
            size(op.packed[d-1]) == dims &&
            size(op.differentiated[d-1]) == dims ||
            throw(DimensionMismatch("mixed transverse workspace shape/config changed"))
        length(w.ky) == op.n[d] ||
            throw(DimensionMismatch("mixed Fourier coefficient count changed"))
        for m = 0:(op.n[d]-1)
            mp = m <= op.n[d] ÷ 2 ? m : m - op.n[d]
            k = iseven(op.n[d]) && m == op.n[d] ÷ 2 ? zero(T) : T(2π) * mp / op.L[d]
            isfinite(k) && w.ky[m+1] == k ||
                throw(ArgumentError("mixed Fourier coefficients changed"))
        end
    end
    for a in (op.stage..., op.temp, op.weighted)
        _mixed_array(a, op, "mixed private field")
    end
    _mixed_noalias(_mixed_operator_arrays(op), "mixed operator")
    return nothing
end

function _mixed_preflight(op, outputs, inputs; extra = ())
    _mixed_storage(op)
    for a in outputs
        _mixed_array(a, op, "mixed output")
    end
    for a in inputs
        _mixed_array(a, op, "mixed input"; finite = true)
    end
    _mixed_noalias((outputs..., inputs..., extra..., _mixed_operator_arrays(op)...), "mixed call")
    return nothing
end

# Raw owners use only private validated roles. No public input is written.
function _mixed_derivative!(out, f, op::MixedShockOperators{D,T}, axis) where {D,T}
    if axis > D || op.n[axis] == 1
        fill!(out, zero(T))
    elseif axis == 1
        for I in CartesianIndices(Base.tail(op.n))
            tail = Tuple(I)
            sbp_deriv!(view(out, :, tail...), view(f, :, tail...), op.sbp)
        end
    else
        pack, diff = op.packed[axis-1], op.differentiated[axis-1]
        for (row, I) in enumerate(CartesianIndices(ntuple(d -> d == axis ? 1 : op.n[d], Val(D))))
            for j = 1:op.n[axis]
                K = CartesianIndex(ntuple(d -> d == axis ? j : I[d], Val(D)))
                pack[row, j] = f[K]
            end
        end
        fourier_deriv_y!(diff, pack, op.transverse[axis-1])
        for (row, I) in enumerate(CartesianIndices(ntuple(d -> d == axis ? 1 : op.n[d], Val(D))))
            for j = 1:op.n[axis]
                K = CartesianIndex(ntuple(d -> d == axis ? j : I[d], Val(D)))
                out[K] = diff[row, j]
            end
        end
    end
    _mixed_finite(out, "mixed derivative axis $axis")
    return out
end

function _mixed_transpose!(out, f, op::MixedShockOperators{D,T}, axis) where {D,T}
    if axis == 1
        for I in CartesianIndices(f)
            op.weighted[I] = (I[1] == 1 || I[1] == op.n[1]) ? T(2) * f[I] : f[I]
        end
        _mixed_finite(op.weighted, "mixed transpose Q inverse input")
        _mixed_derivative!(out, op.weighted, op, 1)
        for I in CartesianIndices(out)
            q = I[1] == 1 || I[1] == op.n[1] ? T(1) / T(2) : one(T)
            boundary = I[1] == 1 ? -one(T) : I[1] == op.n[1] ? one(T) : zero(T)
            out[I] = -q * out[I] + boundary / op.dx[1] * op.weighted[I]
        end
    else
        _mixed_derivative!(out, f, op, axis)
        out .*= -one(T)
    end
    _mixed_finite(out, "mixed transpose axis $axis")
    return out
end

function _mixed_curl!(out, vector, op)
    for (c, plus, plus_axis, minus, minus_axis) in _MIXED_CURL_CHANNELS
        _mixed_derivative!(out[c], vector[plus], op, plus_axis)
        _mixed_derivative!(op.temp, vector[minus], op, minus_axis)
        out[c] .-= op.temp
        _mixed_finite(out[c], "mixed curl component $c")
    end
    return out
end

function _mixed_divergence!(out, vector, op::MixedShockOperators{D}) where {D}
    _mixed_derivative!(out, vector[1], op, 1)
    for d = 2:D
        _mixed_derivative!(op.temp, vector[d], op, d)
        out .+= op.temp
        _mixed_finite(out, "mixed divergence")
    end
    return out
end

"Stage the D-component mixed gradient before copying any public output."
function mixed_gradient!(
    out::NTuple{D,Array{T,D}},
    f::Array{T,D},
    op::MixedShockOperators{D,T},
) where {D,T}
    _mixed_preflight(op, out, (f,))
    for d = 1:D
        _mixed_derivative!(op.stage[d], f, op, d)
    end
    for d = 1:D
        copyto!(out[d], op.stage[d])
    end
    return out
end

"Stage all three curl components; absent spatial derivatives vanish in D2."
function mixed_curl!(
    out::NTuple{3,Array{T,D}},
    vector::NTuple{3,Array{T,D}},
    op::MixedShockOperators{D,T},
) where {D,T}
    _mixed_preflight(op, out, vector)
    _mixed_curl!(op.stage, vector, op)
    for c = 1:3
        copyto!(out[c], op.stage[c])
    end
    return out
end

"Stage mixed divergence; all three supplied components must be finite, including inactive ones."
function mixed_divergence!(
    out::Array{T,D},
    vector::NTuple{3,Array{T,D}},
    op::MixedShockOperators{D,T},
) where {D,T}
    _mixed_preflight(op, (out,), vector)
    _mixed_divergence!(op.stage[1], vector, op)
    copyto!(out, op.stage[1])
    return out
end

"Stage the represented ordinary Euclidean derivative transpose (not the weighted adjoint)."
function mixed_derivative_transpose!(
    out::Array{T,D},
    f::Array{T,D},
    op::MixedShockOperators{D,T},
    axis::Integer,
) where {D,T}
    1 <= axis <= D || throw(ArgumentError("mixed transpose axis must be between 1 and $D"))
    _mixed_preflight(op, (out,), (f,))
    _mixed_transpose!(op.stage[1], f, op, axis)
    copyto!(out, op.stage[1])
    return out
end

# Rules at both x faces for a uniform normal field. At a `:target` face the tangential field enters
# the current through its target, so that the Hall term moves no energy of a disturbance through the
# face. At a `:wall` the electrons do not cross field lines, and their pressure alone leaves an
# electric field. docs/OPEN_HALL_HYBRID.md derives both.
struct _MixedFaces{T}
    normal::T
    kinds::NTuple{2,Symbol}
    targets::NTuple{2,NTuple{2,T}}
end

"""
    MixedHallWorkspace(op; pressure_force=:pressure_gradient)

Private work for serial `mixed_hall_rhs!`. Choose `:pressure_gradient` for
`−Dp/n` or `:enthalpy_gradient` for `−Dh(n)` with isothermal or polytropic
electrons. Both return `gradp = Dp` for these closures.
"""
struct MixedHallWorkspace{D,T}
    n::NTuple{D,Int}
    pe::Array{T,D}
    gradp::NTuple{D,Array{T,D}}
    ninv::Array{T,D}
    E::NTuple{3,Array{T,D}}
    J::NTuple{3,Array{T,D}}
    lapJ::NTuple{3,Array{T,D}}
    rate::NTuple{3,Array{T,D}}
    floor_count::Base.RefValue{Int}
    exact_sums::NTuple{5,_ExactProductSum}
    faces::Union{Nothing,_MixedFaces{T}}
    pressure_force::Symbol
end

function _mixed_pressure_force(policy)
    policy === :pressure_gradient ||
        policy === :enthalpy_gradient ||
        throw(ArgumentError("pressure_force must be :pressure_gradient or :enthalpy_gradient"))
    return policy
end

function MixedHallWorkspace(
    op::MixedShockOperators{D,T};
    faces = nothing,
    pressure_force = :pressure_gradient,
) where {D,T}
    _mixed_storage(op)
    _mixed_pressure_force(pressure_force)
    A() = zeros(T, op.n)
    V() = (A(), A(), A())
    return MixedHallWorkspace(
        op.n,
        A(),
        ntuple(_ -> A(), Val(D)),
        A(),
        V(),
        V(),
        V(),
        V(),
        Ref(0),
        ntuple(_ -> _ExactProductSum(), Val(5)),
        faces,
        pressure_force,
    )
end

_mixed_face_node(op, side, I) = CartesianIndex((side == 1 ? 1 : op.n[1], Tuple(I)...))

# Add (B - target) × x̂ / H with the outward normal at every `:target` face. The current is then the
# adjoint of the curl in the SBP norm, applied to the difference from the target.
_mixed_target_current!(J, B, op, ::Nothing) = nothing
function _mixed_target_current!(J, B, op, faces::_MixedFaces{T}) where {T}
    for side = 1:2
        faces.kinds[side] === :target || continue
        normal = side == 1 ? -one(T) : one(T)
        H, (y, z) = op.sbp.H[side == 1 ? 1 : op.n[1]], faces.targets[side]
        for I in CartesianIndices(Base.tail(op.n))
            K = _mixed_face_node(op, side, I)
            J[2][K] += normal * (B[3][K] - z) / H
            J[3][K] -= normal * (B[2][K] - y) / H
        end
    end
    foreach(a -> _mixed_finite(a, "mixed Hall face current"), J)
    return nothing
end

_mixed_wall_electric!(E, gradient, ninv, scale, op, ::Nothing) = nothing
function _mixed_wall_electric!(E, gradient, ninv, scale, op, faces::_MixedFaces{T}) where {T}
    for side = 1:2
        faces.kinds[side] === :wall || continue
        for I in CartesianIndices(Base.tail(op.n)), c = 1:3
            K = _mixed_face_node(op, side, I)
            factor = scale === nothing ? ninv[K] : scale
            E[c][K] = c <= length(gradient) ? -(gradient[c][K] * factor) : zero(T)
        end
    end
    return nothing
end

_mixed_hall_arrays(w) = (w.pe, w.gradp..., w.ninv, w.E..., w.J..., w.lapJ..., w.rate...)
_mixed_hall_scratch_arrays(w) = map(sum -> sum.limbs, w.exact_sums)

# Mean of the two face differences of each cell over its dual volume, rounded once from
# its exact value. The x faces of the domain carry no difference.
function _mixed_donor_gradient!(out, p, op, d)
    n = op.n[d]
    for I in CartesianIndices(p)
        i = I[d]
        above = i < n ? i + 1 : d == 1 ? i : 1
        below = i > 1 ? i - 1 : d == 1 ? i : n
        width = d == 1 ? op.sbp.H[i] : op.dx[d]
        K, L = Base.setindex(I, above, d), Base.setindex(I, below, d)
        out[I] = _mixed_donor_slope(p[K], p[L], width)
    end
    return nothing
end

# (above - below)/(2*width), rounded once from its exact value.
@inline function _mixed_donor_slope(above::T, below::T, width::T) where {T}
    above == below && return zero(T)
    difference = _eft_two_sum(Float64(above), -Float64(below))
    span = 2 * Float64(width)
    if _boris_accuracy_mode() && _dd_factor(difference[1]) && _dd_factor(span)
        value, certified = _certain_dd(T, _dd_div(difference, (span, 0.0)))
        certified && return value
    end
    Q = _exact_rational
    return _from_exact(T, (Q(above) - Q(below)) / (2 * Q(width)))
end

# Check the coefficients of an electron law whose pressure follows from the density alone. Return
# false for every other law, also for one of another precision.
function _mixed_density_law(closure, ::Type{T}) where {T}
    if closure isa IsothermalElectrons{T}
        _require_finite_nonnegative_real("Te", closure.Te, T)
    elseif closure isa PolytropicElectrons{T}
        _require_finite_nonnegative_real("pe0", closure.pe0, T)
        _require_finite_positive_real("n0", closure.n0, T)
        _require_finite_positive_real("γ", closure.γ, T)
    else
        return false
    end
    return true
end

# log(high/low) with high ≥ low > 0. Keep the relative difference near one
# and avoid an infinite ratio when the two densities have very different scales.
@inline function _mixed_log_ratio(high, low)
    a, b = Float64(high), Float64(low)
    delta = (a - b) / b
    return isfinite(delta) ? log1p(delta) : log(a) - log(b)
end

function _mixed_enthalpy!(h, n, pe, law::IsothermalElectrons)
    reference = minimum(n)
    for i in eachindex(n)
        h[i] = law.Te * _mixed_log_ratio(n[i], reference)
    end
    return h
end

# h(n) - h(r) = γ/(γ-1) * p(n)/n * (1 - (r/n)^(γ-1)). Choose the
# least density for γ ≥ 1 and the greatest otherwise. This keeps the power
# at most one and avoids a large constant offset in the differentiated field.
# The raw operator also admits γ ≤ 1. At γ = 1 use the logarithmic limit.
function _mixed_enthalpy!(h, n, pe, law::PolytropicElectrons{T}) where {T}
    iszero(law.pe0) && return fill!(h, zero(T))
    gamma = Float64(law.γ)
    a = gamma - 1
    reference = a < 0 ? maximum(n) : minimum(n)
    scale = iszero(a) ? 1.0 : gamma / a
    for i in eachindex(n)
        density = n[i]
        if density == reference
            h[i] = zero(T)
            continue
        end
        distance =
            a < 0 ? _mixed_log_ratio(reference, density) : _mixed_log_ratio(density, reference)
        delta = iszero(a) ? distance : -expm1(-abs(a) * distance)
        factor = scale * delta
        temperature = Float64(pe[i]) / density
        if pe[i] >= floatmin(T) &&
           abs(factor) >= floatmin(Float64) &&
           floatmin(Float64) <= temperature < Inf
            h[i] = temperature * factor
        else
            # A subnormal or rounded-away pressure can still give a resolved
            # potential. Keep the unrounded power and scale before rounding.
            Q = _exact_rational
            coefficient = Q(law.pe0) * Q(abs(scale)) * Q(delta) / Q(density)
            value = _polytropic_complete_power(T, Q(density) / Q(law.n0), Q(law.γ), coefficient)
            h[i] = a < 0 ? -value : value
        end
    end
    return h
end

# Reuse scratch that is idle while constructing Ohm's law. Public pe and
# gradp still carry the pressure and its gradient for diagnostics and restart.
function _mixed_enthalpy_gradient!(op::MixedShockOperators{D,T}, n, pe, law) where {D,T}
    h = _mixed_enthalpy!(op.weighted, n, pe, law)
    _mixed_finite(h, "mixed Hall enthalpy")
    cold = iszero(law isa IsothermalElectrons ? law.Te : law.pe0)
    cold ||
        any(x -> abs(x) >= floatmin(T), h) ||
        allequal(n) ||
        throw(ArgumentError("mixed Hall enthalpy underflows as a whole"))
    for d = 1:D
        _mixed_derivative!(op.stage[d], h, op, d)
    end
    return ntuple(d -> op.stage[d], Val(D))
end

# The SBP derivative kills only constants. Each even periodic axis also
# kills its Nyquist mode, so its odd and even rows may differ.
function _mixed_gradient_null(h, op::MixedShockOperators{D}) where {D}
    for I in CartesianIndices(h)
        K = ntuple(d -> d > 1 && iseven(op.n[d]) && iseven(I[d]) ? 2 : 1, Val(D))
        h[I] == h[K...] || return false
    end
    return true
end

function _mixed_hall_electric!(
    B,
    n,
    ui,
    physics::HybridModel,
    op::MixedShockOperators{D,T},
    work::MixedHallWorkspace{D,T};
    out = (),
    pressure = nothing,
    planar_pressure::Bool = false,
    donor_pressure::Bool = false,
) where {D,T}
    !donor_pressure ||
        (!planar_pressure && pressure !== nothing) ||
        throw(ArgumentError("mixed donor gradient requires explicit nonplanar pressure"))
    planar_pressure &&
        (pressure === nothing || !all(isone, Base.tail(op.n))) &&
        throw(
            ArgumentError(
                "planar mixed Hall pressure requires explicit pressure and singleton transverse axes",
            ),
        )
    enthalpy = _mixed_pressure_force(work.pressure_force) === :enthalpy_gradient
    enthalpy &&
        pressure !== nothing &&
        throw(ArgumentError("the enthalpy gradient requires density-only electron pressure"))
    if pressure === nothing
        _mixed_density_law(physics.closure, T) || throw(
            ArgumentError(
                "mixed Hall requires isothermal or polytropic electrons, or explicit pressure",
            ),
        )
    else
        physics.closure isa EvolvingElectrons{T} || throw(
            ArgumentError("mixed Hall stored pressure requires grid-precision EvolvingElectrons"),
        )
    end
    all(_particle_stored_zero, (physics.η, physics.ηH, physics.de2)) ||
        throw(ArgumentError("mixed Hall requires original η=ηH=de2=0"))
    floor = _require_finite_positive_real("nfloor", physics.nfloor, T)
    work.n == op.n || throw(DimensionMismatch("mixed Hall workspace geometry changed"))
    for a in _mixed_hall_arrays(work)
        _mixed_array(a, op, "mixed Hall workspace")
    end
    all(sum -> length(sum.limbs) == _PRODUCT_SUM_LIMBS, work.exact_sums) ||
        throw(ArgumentError("mixed Hall workspace scratch shape changed"))
    inputs = pressure === nothing ? (B..., n, ui...) : (B..., n, ui..., pressure)
    _mixed_preflight(
        op,
        out,
        inputs;
        extra = (_mixed_hall_arrays(work)..., _mixed_hall_scratch_arrays(work)...),
    )
    all(x -> x >= floor, n) ||
        throw(ArgumentError("mixed Hall density must be at least nfloor; clipping is unsupported"))
    if pressure === nothing
        electron_pressure!(work.pe, n, physics.closure)
    else
        if planar_pressure || donor_pressure
            all(>=(zero(T)), pressure) ||
                throw(ArgumentError("mixed Hall donor pressure must be nonnegative"))
        else
            all(>(zero(T)), pressure) ||
                throw(ArgumentError("mixed Hall stored pressure must be strictly positive"))
        end
        copyto!(work.pe, pressure)
    end
    _mixed_finite(work.pe, "mixed Hall pressure")
    if donor_pressure
        for d = 1:D
            _mixed_donor_gradient!(work.gradp[d], work.pe, op, d)
        end
        foreach(a -> _mixed_finite(a, "mixed Hall donor pressure gradient"), work.gradp)
    else
        for d = 1:D
            _mixed_derivative!(work.gradp[d], work.pe, op, d)
        end
    end
    _ohm_ninv!(work.ninv, n, floor, work.floor_count)
    iszero(work.floor_count[]) || throw(ArgumentError("mixed Hall density clipping is unsupported"))
    _mixed_finite(work.ninv, "mixed Hall reciprocal density")
    _mixed_curl!(work.J, B, op)
    _mixed_target_current!(work.J, B, op, work.faces)
    planar_pressure &&
        !all(iszero, work.J[1]) &&
        throw(
            ArgumentError("planar mixed Hall pressure requires exactly zero longitudinal current"),
        )
    for a in work.lapJ
        fill!(a, zero(T))
    end
    gradient = enthalpy ? _mixed_enthalpy_gradient!(op, n, work.pe, physics.closure) : work.gradp
    scale = enthalpy ? one(T) : nothing
    risk = _ohm_field_rows!(
        work.E,
        ui,
        B,
        work.J,
        work.lapJ,
        gradient,
        work.ninv,
        zero(T),
        zero(T),
        scale,
    )
    _mixed_wall_electric!(work.E, gradient, work.ninv, scale, op, work.faces)
    foreach(a -> _mixed_finite(a, "mixed Hall electric field"), work.E)
    # A whole gradient can round to zero before the Ohm products see it.
    # The potential in op.weighted still distinguishes an exact zero.
    if enthalpy && !risk && all(a -> all(iszero, a), gradient)
        risk = !_mixed_gradient_null(op.weighted, op)
    end
    # Report whether the field is too small to differentiate.
    return risk && !_ohm_field_resolved(work.E)
end

"""
    mixed_hall_rhs!(out, B, n, ui, physics, op, work; pressure=nothing, planar_pressure=false)

Raw full Hall induction with strict density and η=ηH=de2=0. Explicit positive
`pressure` supplies the stage value for `EvolvingElectrons`. Set
`planar_pressure=true` to admit nonnegative pressure on singleton transverse
axes, where the pressure electric field is longitudinal and its curl vanishes.
By default the pressure follows from the density by `IsothermalElectrons` or
`PolytropicElectrons` of the grid precision. For these laws the workspace
can select `pressure_force=:enthalpy_gradient` to form `−Dh(n)` directly,
where `h′(n) = p′(n)/n`. The default is `−Dp/n`. The method reuses
canonical pressure, reciprocal, completed Ohm rows and Faraday sign. Ohm
products outside the normal range are recomputed exactly and rounded once. A
field that underflows as a whole rejects before publication.
Return private borrowed E/J/pressure/reciprocal/rate
and an exact stored-source face-work budget, valid until workspace reuse.
No SAT, projection or time step is implicitly performed.
"""
function mixed_hall_rhs!(
    out::NTuple{3,Array{T,D}},
    B::NTuple{3,Array{T,D}},
    n::Array{T,D},
    ui::NTuple{3,Array{T,D}},
    physics::HybridModel,
    op::MixedShockOperators{D,T},
    work::MixedHallWorkspace{D,T};
    pressure = nothing,
    planar_pressure::Bool = false,
    donor_pressure::Bool = false,
) where {D,T}
    underflows = _mixed_hall_electric!(
        B,
        n,
        ui,
        physics,
        op,
        work;
        out,
        pressure,
        planar_pressure,
        donor_pressure,
    )
    underflows && throw(ArgumentError("mixed Hall Ohm field underflows as a whole"))
    _mixed_curl!(work.rate, work.E, op)
    _faraday_negate!(work.rate)
    foreach(a -> _mixed_finite(a, "mixed Hall magnetic rate"), work.rate)
    budget = _mixed_magnetic_budget(B, work.E, work.J, work.rate, op, work.exact_sums, work.faces)
    report = (
        E = work.E,
        J = work.J,
        pe = work.pe,
        gradp = work.gradp,
        ninv = work.ninv,
        rate = work.rate,
        budget = budget,
    )
    for c = 1:3
        copyto!(out[c], work.rate[c])
    end
    return report
end

# Sum products over both x faces and over the interior. The faces have half weight.
function _mixed_qdot(a, b, op)
    return _mixed_qdot(a, b, op, _ExactProductSum(), _ExactProductSum())
end
function _mixed_qdot(a, b, op, face::_ExactProductSum, interior::_ExactProductSum)
    _reset_product_sum!(face)
    _reset_product_sum!(interior)
    for c = 1:3, I in CartesianIndices(a[c])
        total = I[1] == 1 || I[1] == op.n[1] ? face : interior
        _add_product!(total, a[c][I], b[c][I])
    end
    return _exact_rational(interior) + _exact_rational(face) / 2
end

# The part of both x faces.
function _mixed_face_qdot(a, b, op, face::_ExactProductSum)
    _reset_product_sum!(face)
    for c = 1:3, I in CartesianIndices(Base.tail(op.n)), side = 1:2
        K = _mixed_face_node(op, side, I)
        _add_product!(face, a[c][K], b[c][K])
    end
    return _exact_rational(face) / 2
end

# Add the outward energy flux density E×B at one node of an x face with the given normal, for the
# tangential field (By, Bz) of the face.
@inline function _add_poynting!(total, E, (By, Bz), K, normal)
    _add_product!(total, normal * E[2][K], Bz)
    _add_product!(total, -normal * E[3][K], By)
    return nothing
end

# The tangential field that carries the energy through a face: the target where the current uses it.
@inline function _mixed_face_field(B, K, side, faces)
    faces !== nothing && faces.kinds[side] === :target && return faces.targets[side]
    return (B[2][K], B[3][K])
end

function _mixed_magnetic_budget(B, E, J, rate, op::MixedShockOperators{D}) where {D}
    return _mixed_magnetic_budget(B, E, J, rate, op, ntuple(_ -> _ExactProductSum(), Val(5)))
end
function _mixed_magnetic_budget(
    B,
    E,
    J,
    rate,
    op::MixedShockOperators{D},
    sums::NTuple{5,_ExactProductSum},
    faces = nothing,
) where {D}
    volume = prod(map(_exact_rational, op.dx))
    area = prod(map(_exact_rational, Base.tail(op.dx)))
    outward = sums[1]
    _reset_product_sum!(outward)
    for side = 1:2, I in CartesianIndices(Base.tail(op.n))
        K = _mixed_face_node(op, side, I)
        _add_poynting!(outward, E, _mixed_face_field(B, K, side, faces), K, side == 1 ? -1 : 1)
    end
    poynting = area * _exact_rational(outward)
    power = volume * _mixed_qdot(B, rate, op, sums[2], sums[3])
    current_work = volume * _mixed_qdot(J, E, op, sums[4], sums[5])
    return (
        magnetic_power = power,
        current_work = current_work,
        outward_poynting = poynting,
        identity_residual = power + current_work + poynting,
    )
end

"Exact rational stored-source mixed magnetic power, current work and two-face Poynting ledger."
function mixed_magnetic_rate_budget(
    B::NTuple{3,Array{T,D}},
    E::NTuple{3,Array{T,D}},
    J::NTuple{3,Array{T,D}},
    rate::NTuple{3,Array{T,D}},
    op::MixedShockOperators{D,T},
) where {D,T}
    _mixed_preflight(op, (), (B..., E..., J..., rate...))
    return _mixed_magnetic_budget(B, E, J, rate, op)
end
