# Shared resident cross-cell policy, included in each device extension.
_des_cross_reuse(::Nothing) = false
_des_cross_reuse(cross) = get(cross, :pairing, :matched) === :reuse

function _des_cross_pairing(settings, owner)
    required = (:species, :gcoeff)
    settings isa NamedTuple &&
        all(k -> haskey(settings, k), required) &&
        all(k -> k in (required..., :pairing), keys(settings)) ||
        throw(ArgumentError("$owner cross Coulomb requires species and gcoeff and accepts pairing"))
    pairing = get(settings, :pairing, :matched)
    (pairing === :matched || pairing === :reuse) ||
        throw(ArgumentError("$owner cross Coulomb pairing must be :matched or :reuse"))
    return pairing
end

function _des_cross_cap(cross, a, b)
    smaller = min(a, b)
    iszero(smaller) && return 0
    # The larger side can differ between cells. Each interacting cell
    # consumes at least one row from each population.
    return _des_cross_reuse(cross) ? a + b - 1 : smaller
end

# The normalized product survives even if gcoeff*dt by itself falls outside
# the native range. Occupancy and the represented marker weight enter later.
function _des_cross_scaled_interval(coefficient::T, dt::T) where {T}
    a, ea = frexp(coefficient)
    b, eb = frexp(dt)
    Q = HybridPlasmaPIC._exact_rational
    return HybridPlasmaPIC._from_exact(T, Q(a) * Q(b)), Int32(ea + eb)
end

@inline _des_cross_repeats(slot, smaller, larger) = div(larger - 1 - slot, smaller) + 1
