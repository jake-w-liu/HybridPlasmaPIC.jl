# Unmetered midpoint current. Use the same factors as the legacy
# per-component passes, with one geometry lookup for all components.
# The corrected current is not yet known, so its candidate storage
# can hold one species' raw deposition until the continuity solve.
# The next curl, or planar longitudinal solve, overwrites the unsigned
# accumulator before any other field operation reads it.
function _empic_signed_current!(
    out::NTuple{K,Array{T,D}},
    raw,
    magnitude,
    species,
    g,
    shape,
    components::NTuple{K,Int},
) where {K,T,D}
    foreach(a -> fill!(a, zero(T)), out)
    isempty(species) && return out
    volume = _moment_volume(g)
    foreach(a -> fill!(a, zero(T)), magnitude)
    visits = _signed_sum_visits(g, shape, species)
    lost = volume.lost
    for ps in species
        factors = map(c -> (ps.weight, ps.v[c]), components)
        scale = ps.q / volume.volume
        masks = _deposit_moments_kernel!(
            raw,
            ps,
            factors,
            g,
            shape,
            Val(true),
            1:nparticles(ps),
            (values = magnitude, scale = scale),
            visits,
        )
        for k = 1:K
            state = _finish_moment!(
                out[k],
                raw[k],
                ps,
                factors[k],
                g,
                shape,
                ps.q,
                _moment_state(masks, k),
                Val(:prescale),
                true,
            )
            lost |= state.lost || any(_deposition_range_lost, out[k])
        end
    end
    for k = 1:K
        current = out[k]
        if lost
            _empic_exact_current_sum!(
                current,
                species,
                species,
                trues(length(species)),
                g,
                shape,
                components[k],
                Val(:stored_positions),
            )
        else
            pending = nothing
            for I in eachindex(current)
                bound = magnitude[k][I]
                if !iszero(bound) && (
                    abs(current[I]) <= sqrt(eps(T)) * bound || (
                        visits !== nothing &&
                        _signed_sum_unresolved(current[I], bound, visits[I] + length(species))
                    )
                )
                    pending === nothing && (pending = Array{_DyadicSum}(undef, g.n))
                    pending[I] = _DyadicSum()
                end
            end
            if pending !== nothing
                _recover_signed_rows!(
                    current,
                    pending,
                    species,
                    g,
                    shape,
                    one(T),
                    zero(T),
                    components[k],
                )
            end
        end
        all(isfinite, current) ||
            throw(ArgumentError("electromagnetic deposited current exceeds numeric range"))
    end
    return out
end

# Midpoints belong to private trajectory buffers. Borrow their vectors
# for the deposit without exchanging their contents with particle storage.
function _empic_mobile_midpoints(work)
    return [
        _empic_midpoint_row(ps, work.midpoints[i]) for
        (i, ps) in enumerate(work.staged) if work.mobile[i]
    ]
end
_empic_midpoint_row(ps::ParticleSet{D,T}, mid) where {D,T} =
    ParticleSet{D,T}(mid, ps.v, ps.weight, ps.id, ps.tag, ps.q, ps.m)

function _empic_collection_current!(stage::EMPIC, work)
    return _empic_signed_current!(
        stage.Jraw,
        stage.J,
        stage.curlB,
        _empic_mobile_midpoints(work),
        stage.g,
        stage.shape,
        (1, 2, 3),
    )
end

function _empic_collection_current!(stage::EMPIC1D, work)
    _empic_signed_current!(
        (stage.Jy,),
        (stage.dBz,),
        (stage.Jx,),
        _empic_mobile_midpoints(work),
        stage.g,
        stage.shape,
        (2,),
    )
    _zero_nyquist_mode!(stage.Jy)
    return stage.Jy
end

function _empic_screened_Jx0(stage::EMPIC1D{T}, work) where {T}
    value = _empic1d_collection_Jx0(stage, work)
    bound = zero(T)
    additions = length(work.staged)
    L = stage.g.L[1]
    for (i, ps) in enumerate(work.staged)
        work.mobile[i] || continue
        iszero(ps.q) && continue
        additions += nparticles(ps)
        magnitude = zero(T)
        @inbounds for p in eachindex(ps.weight)
            magnitude += abs(ps.weight[p] * ps.v[1][p])
        end
        bound += abs(ps.q) * magnitude / L
    end
    if !iszero(bound) &&
       (abs(value) <= sqrt(eps(T)) * bound || _signed_sum_unresolved(value, bound, additions))
        total = _ExactTripleSum()
        for (i, ps) in enumerate(work.staged)
            work.mobile[i] || continue
            for p in eachindex(ps.weight)
                _add_product!(total, ps.q, ps.weight[p], ps.v[1][p])
            end
        end
        value = _from_exact(T, _exact_rational(total) / _exact_rational(L))
        isfinite(value) ||
            throw(ArgumentError("electromagnetic mean current exceeds numeric range"))
    end
    return value
end
