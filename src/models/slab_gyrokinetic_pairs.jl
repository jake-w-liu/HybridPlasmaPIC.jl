struct _SlabPairReport
    relaxed_pairs::NTuple{2,Int}
    kinetic_rounding::_SlabPitchQ
    field_energy_change::_SlabPitchQ
    parallel_rounding::_SlabPitchQ
end

struct _SlabMirrorPairReport
    relaxed_pairs::NTuple{2,Int}
    kinetic_rounding::_SlabPitchQ
    field_energy_change::_SlabPitchQ
    parallel_rounding::_SlabPitchQ
    perpendicular_energy_transfer::_SlabPitchQ
end

struct _SlabPairRelaxation{T,R}
    rate::T
    weighted::Bool
    rng::Random.Xoshiro
    trial_rng::Random.Xoshiro
    mu::Vector{Vector{T}}
    radius::Vector{Vector{T}}
    cells::Vector{Int}
    order::Vector{Int}
    inverse_cell_length::NTuple{3,_SlabPitchQ}
    report::Base.RefValue{R}
end

_sg_zero_pair_report(::Type{_SlabPairReport}) =
    _SlabPairReport((0, 0), zero(_SlabPitchQ), zero(_SlabPitchQ), zero(_SlabPitchQ))
_sg_zero_pair_report(::Type{_SlabMirrorPairReport}) = _SlabMirrorPairReport(
    (0, 0),
    zero(_SlabPitchQ),
    zero(_SlabPitchQ),
    zero(_SlabPitchQ),
    zero(_SlabPitchQ),
)
_sg_zero_collision_report(::_SlabPairRelaxation{T,R}) where {T,R} = _sg_zero_pair_report(R)

function _sg_pair_setup(::Type{T}, rate, rng, owners, counts, g, mirror, weighted::Bool) where {T}
    isfinite(rate) && _stored_positive(rate) ||
        throw(ArgumentError("gyrocentre pair collision rate must be finite and positive"))
    stored = _require_finite_positive_real("gyrocentre pair collision rate", rate, T)
    rng isa Random.Xoshiro ||
        throw(ArgumentError("active gyrocentre pair relaxation requires an explicit Xoshiro"))
    _validate_collisional_rng(rng)
    if !weighted
        for population in owners
            first_positive = findfirst(_stored_positive, population.weight)
            first_positive === nothing && continue
            weight = population.weight[first_positive]
            all(w -> iszero(w) || w == weight, population.weight) || throw(
                ArgumentError(
                    "gyrocentre pair relaxation requires equal positive weights within each population",
                ),
            )
        end
    end
    count = maximum(counts)
    inverse_cell_length = map((n, length) -> n / _exact_rational(length), g.n, g.L)
    report = _sg_zero_pair_report(mirror === nothing ? _SlabPairReport : _SlabMirrorPairReport)
    return _SlabPairRelaxation(
        stored,
        weighted,
        deepcopy(rng),
        deepcopy(rng),
        [zeros(T, n) for n in counts],
        [zeros(T, n) for n in counts],
        Vector{Int}(undef, count),
        Vector{Int}(undef, count),
        inverse_cell_length,
        Ref(report),
    )
end

function _sg_collision_law(::Type{T}, work::_SlabPairRelaxation, h) where {T}
    depth = _from_exact(T, _exact_rational(work.rate) * _exact_rational(h) / 2)
    probability = -expm1(-depth)
    0 < probability <= 1 ||
        throw(ArgumentError("gyrocentre pair relaxation probability is not representable"))
    return probability
end

# Conditioning dv₁ dv₂ dμ₁ dμ₂ on the two pair invariants leaves a
# projected parallel coordinate with density proportional to 1-x².
function _sg_pair_sample(rng, ::Type{T}) where {T}
    Q = _exact_rational
    while true
        x = 2Q(rand(rng, T)) - 1
        Q(rand(rng, T)) < 1 - x^2 && return x, Q(rand(rng, T))
    end
end

function _sg_pair_parallel(::Type{T}, mean, target_a, target_b, max_difference_squared) where {T}
    Q = _exact_rational
    a, b = _from_exact(T, target_a), _from_exact(T, target_b)
    isfinite(a) && isfinite(b) ||
        throw(ArgumentError("relaxed gyrocentre pair velocity is not representable"))
    if (Q(a) - Q(b))^2 > max_difference_squared
        # Both nearest stores are at most one representable step outwards.
        # Adjacent stores have no distinct inward pair. Use the rounded mean.
        lo, hi = nextfloat(min(a, b)), prevfloat(max(a, b))
        if lo > hi
            a = b = _from_exact(T, mean)
        elseif a >= b
            a, b = hi, lo
        else
            a, b = lo, hi
        end
    end
    return a, b
end

function _sg_pair_moments(::Type{T}, target_a, target_b) where {T}
    ma, mb = _from_exact(T, target_a), _from_exact(T, target_b)
    isfinite(ma) && isfinite(mb) && ma >= 0 && mb >= 0 ||
        throw(ArgumentError("relaxed gyrocentre pair moment is not representable"))
    return ma, mb
end

function _sg_pair_row(::Type{T}, va, vb, B, mass, internal, rng) where {T}
    Q = _exact_rational
    x, split = _sg_pair_sample(rng, T)
    mean = (Q(va) + Q(vb)) / 2
    offset = x * _scaled_positive_rational_root(T, internal, RoundDown)
    a, b = _sg_pair_parallel(T, mean, mean + offset, mean - offset, 4 * internal)
    leftover = mass * (internal - ((Q(a) - Q(b)) / 2)^2) / B
    leftover >= 0 ||
        throw(ArgumentError("gyrocentre pair exceeds its original relative kinetic energy"))
    ma, mb = _sg_pair_moments(T, split * leftover, (1 - split) * leftover)
    return a, b, ma, mb
end

function _sg_weighted_pair_row(
    ::Type{T},
    velocity_a::T,
    velocity_b::T,
    moment_a::T,
    moment_b::T,
    wa::_SlabPitchQ,
    wb::_SlabPitchQ,
    B::_SlabPitchQ,
    mass::_SlabPitchQ,
    rng::Random.Xoshiro,
) where {T<:Union{Float32,Float64}}
    Q = _exact_rational
    va, vb, mua, mub = Q(velocity_a), Q(velocity_b), Q(moment_a), Q(moment_b)
    total_weight = wa + wb
    mean = (wa * va + wb * vb) / total_weight
    # The centre energy is fixed by momentum. The reduced weight gives the
    # coefficient of the squared separation in the remaining energy.
    parallel_scale = mass * wa * wb / (2 * total_weight)
    internal = parallel_scale * (va - vb)^2 + B * (wa * mua + wb * mub)
    max_difference_squared = internal / parallel_scale
    x, split = _sg_pair_sample(rng, T)
    difference = x * _scaled_positive_rational_root(T, max_difference_squared, RoundDown)
    a, b = _sg_pair_parallel(
        T,
        mean,
        mean + wb * difference / total_weight,
        mean - wa * difference / total_weight,
        max_difference_squared,
    )
    aq, bq = Q(a), Q(b)
    leftover = internal - parallel_scale * (aq - bq)^2
    leftover >= 0 ||
        throw(ArgumentError("gyrocentre pair exceeds its original relative kinetic energy"))
    ma, mb = _sg_pair_moments(T, split * leftover / (B * wa), (1 - split) * leftover / (B * wb))
    energy =
        mass * (wa * (aq^2 - va^2) + wb * (bq^2 - vb^2)) / 2 +
        B * (wa * (Q(ma) - mua) + wb * (Q(mb) - mub))
    impulse = mass * (wa * (aq - va) + wb * (bq - vb))
    return a, b, ma, mb, energy, impulse
end

# Fixed parallel velocities keep each marker's spatial symplectic term and
# parallel B* unchanged. The two local magnetic energies have a uniform
# conditional share under dμₐ dμᵦ at fixed positive total perpendicular energy.
function _sg_mirror_pair_moments(::Type{T}, Ba, Bb, mua, mub, rng) where {T}
    Q = _exact_rational
    available = Ba * Q(mua) + Bb * Q(mub)
    share = Q(rand(rng, T))
    ma = _from_exact(T, share * available / Ba)
    mb = _from_exact(T, (1 - share) * available / Bb)
    isfinite(ma) && isfinite(mb) ||
        throw(ArgumentError("relaxed mirror gyrocentre pair moment is not representable"))
    return ma, mb
end

function _sg_mirror_pair_radius_changed(::Type{T}, population, B, old_mu, new_mu) where {T}
    isequal(old_mu, new_mu) && return false
    q, m = population.q, population.m
    return !isequal(_sg_radius(T, q, m, B, old_mu), _sg_radius(T, q, m, B, new_mu))
end

function _sg_pair_cell!(work, positions, weights, n)
    Q = _exact_rational
    linear = LinearIndices(n)
    used = 0
    for p in eachindex(weights)
        iszero(weights[p]) && continue
        node = ntuple(d -> floor(Int, Q(positions[d][p]) * work.inverse_cell_length[d]) + 1, 3)
        work.cells[p] = linear[node...]
        used += 1
        work.order[used] = p
    end
    active = view(work.order, 1:used)
    sort!(active; by = p -> (work.cells[p], p))
    return active
end

function _sg_stage_collision!(st, stage, work::_SlabPairRelaxation{T}, probability) where {T}
    Q = _exact_rational
    B = Q(st.B0)
    mirror = st.mirror
    count = 0
    radius_changed = false
    energy = impulse = transfer = zero(_SlabPitchQ)
    rng = work.trial_rng
    for (k, population) in enumerate(st.owners)
        row, mu, radius = stage[k], work.mu[k], work.radius[k]
        order = _sg_pair_cell!(work, row.X, population.weight, st.g.n)
        mass = Q(population.m)
        lo = firstindex(order)
        while lo <= lastindex(order)
            hi = lo
            cell = work.cells[order[lo]]
            while hi < lastindex(order) && work.cells[order[hi+1]] == cell
                hi += 1
            end
            hi > lo && Random.shuffle!(rng, view(order, lo:hi))
            for i = lo:2:(hi-1)
                a, b = order[i], order[i+1]
                va, vb, mua, mub = row.vpar[a], row.vpar[b], mu[a], mu[b]
                if iszero(mua) && iszero(mub) && (mirror !== nothing || va == vb)
                    continue
                end
                rand(rng, T) < probability || continue
                weight = Q(population.weight[a])
                if mirror === nothing
                    if work.weighted && population.weight[a] != population.weight[b]
                        na, nb, ma, mb, de, dp = _sg_weighted_pair_row(
                            T,
                            va,
                            vb,
                            mua,
                            mub,
                            weight,
                            Q(population.weight[b]),
                            B,
                            mass,
                            rng,
                        )
                        energy += de
                        impulse += dp
                    else
                        internal = ((Q(va) - Q(vb)) / 2)^2 + B * (Q(mua) + Q(mub)) / mass
                        na, nb, ma, mb = _sg_pair_row(T, va, vb, B, mass, internal, rng)
                        energy +=
                            weight * (
                                mass * (Q(na)^2 + Q(nb)^2 - Q(va)^2 - Q(vb)^2) / 2 +
                                B * (Q(ma) + Q(mb) - Q(mua) - Q(mub))
                            )
                        impulse += weight * mass * (Q(na) + Q(nb) - Q(va) - Q(vb))
                    end
                    row.vpar[a], row.vpar[b] = na, nb
                else
                    za, zb = row.X[3][a], row.X[3][b]
                    Ba = _sg_mirror_field(mirror, za, st.g.L[3], st.B0).B
                    Bb = za == zb ? Ba : _sg_mirror_field(mirror, zb, st.g.L[3], st.B0).B
                    ma, mb = _sg_mirror_pair_moments(T, Ba, Bb, mua, mub, rng)
                    da = Ba * (Q(ma) - Q(mua))
                    db = Bb * (Q(mb) - Q(mub))
                    energy += weight * (da + db)
                    # Only the loss matched by a gain is a transfer.
                    transfer += weight * (abs(da) + abs(db) - abs(da + db)) / 2
                    # Equal rounded reference radii can hide different local rings.
                    radius_changed =
                        radius_changed ||
                        _sg_mirror_pair_radius_changed(T, population, Ba, mua, ma) ||
                        _sg_mirror_pair_radius_changed(T, population, Bb, mub, mb)
                end
                ra = _sg_radius(T, population.q, population.m, st.B0, ma)
                rb = _sg_radius(T, population.q, population.m, st.B0, mb)
                if mirror === nothing
                    radius_changed |= !isequal(ra, radius[a]) || !isequal(rb, radius[b])
                end
                mu[a], mu[b], radius[a], radius[b] = ma, mb, ra, rb
                count = Base.checked_add(count, 1)
            end
            lo = hi + 1
        end
    end
    return (; count, energy, impulse, transfer, radius_changed)
end

function _sg_collision_receipt(
    ::_SlabPairRelaxation{T,_SlabPairReport},
    first,
    second,
    field_change,
) where {T}
    return _SlabPairReport(
        (first.count, second.count),
        first.energy + second.energy,
        field_change,
        first.impulse + second.impulse,
    )
end

function _sg_collision_receipt(
    ::_SlabPairRelaxation{T,_SlabMirrorPairReport},
    first,
    second,
    field_change,
) where {T}
    return _SlabMirrorPairReport(
        (first.count, second.count),
        first.energy + second.energy,
        field_change,
        first.impulse + second.impulse,
        first.transfer + second.transfer,
    )
end
