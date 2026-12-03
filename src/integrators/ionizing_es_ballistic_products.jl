const _IonizingESProductBirth{D,T} = @NamedTuple{
    ids::NTuple{2,UInt64},
    cell::Int,
    electron_position::NTuple{D,T},
    ion_position::NTuple{D,T},
    elapsed::_IonizingESQ,
}
const _IonizingESBallisticRun{T} = @NamedTuple{dt::T, count::Int}

mutable struct _IonizingESBallisticProducts{D,T}
    elapsed::_IonizingESQ
    intervals::Vector{_IonizingESBallisticRun{T}}
    origins::Vector{_IonizingESProductBirth{D,T}}
end

struct _IonizingESBallisticStage{D,T}
    transport::_IonizingESBallisticProducts{D,T}
    elapsed::_IonizingESQ
    run::_IonizingESBallisticRun{T}
    extend::Bool
    origins::Vector{_IonizingESProductBirth{D,T}}

    function _IonizingESBallisticStage(
        transport::_IonizingESBallisticProducts{D,T},
        elapsed::_IonizingESQ,
        run::_IonizingESBallisticRun{T},
        extend::Bool,
        origins::Vector{_IonizingESProductBirth{D,T}},
    ) where {D,T}
        return new{D,T}(transport, elapsed, run, extend, origins)
    end
end

function _ionizing_es_ballistic_products(::Val{D}, ::Type{T}) where {D,T}
    return _IonizingESBallisticProducts{D,T}(
        zero(_IonizingESQ),
        _IonizingESBallisticRun{T}[],
        _IonizingESProductBirth{D,T}[],
    )
end

function _ionizing_es_ballistic_candidate(
    transport::_IonizingESBallisticProducts{D,T},
    h::T,
) where {D,T}
    intervals = transport.intervals
    extend = !isempty(intervals) && isequal(last(intervals).dt, h)
    count = extend ? Base.checked_add(last(intervals).count, 1) : 1
    return _IonizingESBallisticStage(
        transport,
        transport.elapsed + _exact_rational(h),
        (; dt = h, count),
        extend,
        _IonizingESProductBirth{D,T}[],
    )
end

_ionizing_es_ballistic_candidate(::Nothing, h) = nothing

function _ionizing_es_record_product!(candidate::_IonizingESBallisticStage, ids, e, i, p, j, cell)
    push!(
        candidate.origins,
        (;
            ids,
            cell,
            electron_position = map(x -> x[p], e.x),
            ion_position = map(x -> x[j], i.x),
            candidate.elapsed,
        ),
    )
    return nothing
end

_ionizing_es_record_product!(::Nothing, ids, e, i, p, j, cell) = nothing

function _ionizing_es_reserve_ballistic!(candidate::_IonizingESBallisticStage, events::Int)
    transport = candidate.transport
    length(candidate.origins) == events - length(transport.origins) ||
        throw(ArgumentError("ballistic product candidates disagree with recombination events"))
    sizehint!(transport.origins, events; shrink = false)
    if !candidate.extend
        count = Base.checked_add(length(transport.intervals), 1)
        sizehint!(transport.intervals, count; shrink = false)
    end
    return nothing
end

_ionizing_es_reserve_ballistic!(::Nothing, events::Int) = nothing

function _ionizing_es_publish_ballistic!(candidate::_IonizingESBallisticStage)
    transport = candidate.transport
    if candidate.extend
        transport.intervals[end] = candidate.run
    else
        push!(transport.intervals, candidate.run)
    end
    append!(transport.origins, candidate.origins)
    transport.elapsed = candidate.elapsed
    return nothing
end

_ionizing_es_publish_ballistic!(::Nothing) = nothing

function _ionizing_es_product_axis_cell(x, period, dx)
    isfinite(x) && 0 <= x < period ||
        throw(ArgumentError("neutral product source position is outside the periodic box"))
    return floor(Int, _periodic_cell_position(x, period, dx))
end

function _ionizing_es_product_chart(x, period, dx, n)
    cell = _ionizing_es_product_axis_cell(x, period, dx)
    represented = _exact_rational(x)
    # A division that rounds to n assigns this right-side edge to cell zero.
    # Use its neighboring image so the center of mass does not bisect the box.
    return cell < n ? (cell, represented) : (0, represented - _exact_rational(period))
end

function _ionizing_es_product_charts(g, origin, strides)
    e = map(_ionizing_es_product_chart, origin.electron_position, g.L, g.dx, g.n)
    i = map(_ionizing_es_product_chart, origin.ion_position, g.L, g.dx, g.n)
    cells = map(first, e)
    cells == map(first, i) && 1 + sum(map(*, cells, strides)) == origin.cell ||
        throw(ArgumentError("recombination product parents must share their recorded cell"))
    return e, i
end

function _ionizing_es_product_position(
    g::FourierGrid{D},
    origin,
    elapsed,
    velocity,
    masses,
    periods,
    strides,
) where {D}
    charts_e, charts_i = _ionizing_es_product_charts(g, origin, strides)
    mass_e, mass_i = masses
    mass = mass_e + mass_i
    age = elapsed - origin.elapsed
    age >= 0 || throw(ArgumentError("neutral product source precedes its birth"))
    return ntuple(Val(D)) do d
        x = (mass_e * last(charts_e[d]) + mass_i * last(charts_i[d])) / mass
        L = periods[d]
        return _periodic_coordinate(x + age * velocity[d], zero(L), L, L)
    end
end

function _ionizing_es_product_cell(g::FourierGrid{D}, position, strides) where {D}
    index = 1
    for d = 1:D
        c = _ionizing_es_product_axis_cell(position[d], g.L[d], g.dx[d])
        index += (c < g.n[d] ? c : 0) * strides[d]
    end
    return index
end

function _ionizing_es_product_source_cell(
    g::FourierGrid{D,T},
    origin,
    elapsed,
    velocity,
    masses,
    periods,
    strides,
) where {D,T}
    position = _ionizing_es_product_position(g, origin, elapsed, velocity, masses, periods, strides)
    represented = map(position, g.L) do x, L
        return _periodic_coordinate(_from_exact(T, x), zero(T), L, L)
    end
    return _ionizing_es_product_cell(g, represented, strides)
end

function _ionizing_es_ballistic_snapshot(st, transport::_IonizingESBallisticProducts)
    Q = _exact_rational
    g = st.inner.g
    periods = map(Q, g.L)
    strides = _particle_cell_strides(g)
    masses = map(pair -> Q(last(pair)), st.factors)
    stock = st.product_stock
    particles = map(eachindex(transport.origins)) do j
        event, origin = st.recombination.events[j], transport.origins[j]
        velocity = _ionizing_es_product_velocity(st, event)
        position = _ionizing_es_product_position(
            g,
            origin,
            transport.elapsed,
            velocity,
            masses,
            periods,
            strides,
        )
        return (;
            event.ids,
            birth_step = event.step,
            birth_elapsed = origin.elapsed,
            weight = stock === nothing ? Q(event.debit) : stock.available[j],
            position,
            velocity,
        )
    end
    return (; transport.elapsed, particles)
end
