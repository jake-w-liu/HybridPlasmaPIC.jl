struct _MixedPencilHeatHalo{T}
    ranks::NTuple{2,Int}
    send::NTuple{2,Vector{T}}
    recv::NTuple{2,Vector{T}}
end

# `transfer` holds the heat that each owned cell gains from its upper neighbor on every
# axis, and `below` the same quantity for the edges under the first owned plane of an axis
# split between processes. `samples` exchanges the two halves of those edges when both
# nodes of an edge contribute to it.
mutable struct _MixedPencilConduction{D,C,L,B,H,S}
    const conductivity::C
    const law::L
    const transfer::NTuple{D,Array{NTuple{2,Float64},D}}
    const below::B
    const rowsum::NTuple{2,Rational{BigInt}}
    const halos::H
    const samples::S
end

mutable struct _MixedPencilThermalWork{D,T,R,H,C,S}
    const faces::NTuple{2,T}
    const walls::NTuple{2,Bool}
    const bath_faces::H
    const conduction::C
    const thermostat::S
    const stage::R
    const rates::NTuple{4,R}
    const flux::NTuple{D,R}
    const divergence::R
end

function _mixed_pencil_inflow_pressure(value, ::Type{T}) where {T}
    value === nothing && return nothing
    value isa NTuple{2,T} && all(v -> isfinite(v) && v > zero(T), value) || throw(
        ArgumentError(
            "mixed Hall electron inflow needs two strictly positive finite grid-precision pressures",
        ),
    )
    return value
end

function _mixed_pencil_bath_faces(heat, bath, ::Type{T}) where {T}
    general =
        HybridPlasmaPIC._open_hall_bath_faces(bath, T; allow_affine = true, allow_finite = true)
    heat === nothing && return general
    heat isa Tuple{Real,Real} ||
        throw(ArgumentError("mixed Hall outward electron heat flux needs a (low, high) real pair"))
    prescribed = HybridPlasmaPIC._open_hall_bath_faces(map(q -> (outward_flux = q,), heat), T)
    general === nothing && return prescribed
    prescribed === nothing && return general
    return map(general, prescribed) do face, flux
        face === nothing && return flux
        flux === nothing ||
            throw(ArgumentError("mixed Hall requires one electron heat law per face"))
        return face
    end
end

_mixed_pencil_robin(::Nothing) = false
_mixed_pencil_robin(faces::Tuple) = any(HybridPlasmaPIC._open_hall_robin_heat, faces)
_mixed_pencil_affine_heat(::Nothing) = false
_mixed_pencil_affine_heat(faces::Tuple) = any(HybridPlasmaPIC._open_hall_affine_heat, faces)
_mixed_pencil_affine_heat(w::_MixedPencilThermalWork) = _mixed_pencil_affine_heat(w.bath_faces)
_mixed_pencil_relaxing_bath(::Nothing) = false
_mixed_pencil_relaxing_bath(faces::Tuple) = any(HybridPlasmaPIC._open_hall_relaxing_bath, faces)
_mixed_pencil_timed_heat(::Nothing) = false
_mixed_pencil_timed_heat(faces::Tuple) = any(HybridPlasmaPIC._open_hall_timed_heat, faces)
_mixed_pencil_timed_heat(w::_MixedPencilThermalWork) = _mixed_pencil_timed_heat(w.bath_faces)
_mixed_pencil_finite_bath(::Nothing) = false
_mixed_pencil_finite_bath(faces::Tuple) = any(HybridPlasmaPIC._open_hall_finite_bath, faces)
_mixed_pencil_heat_phase(::Nothing) = false
_mixed_pencil_heat_phase(w::_MixedPencilThermalWork) =
    _mixed_pencil_timed_heat(w) || _mixed_pencil_finite_bath(w.bath_faces)
_mixed_pencil_directional_heat(faces) =
    _mixed_pencil_robin(faces) || _mixed_pencil_affine_heat(faces)

function _mixed_pencil_conductivity(
    op::DistributedMixedShockOperators{D,T},
    coefficient,
) where {D,T}
    coefficient === nothing && return nothing
    if coefficient isa NamedTuple
        coefficients =
            HybridPlasmaPIC._open_hall_aligned_conductivity(coefficient, T; allow_limit = true)
        return iszero(coefficients.parallel) ? nothing : coefficients
    end
    canonical(k) = HybridPlasmaPIC._open_hall_conductivity_value(T, k)
    if coefficient isa Tuple
        length(coefficient) == D || throw(
            DimensionMismatch(
                "distributed mixed Hall conductivity needs one coefficient per spatial axis",
            ),
        )
        axes = map(canonical, coefficient)
    else
        value = canonical(coefficient)
        axes = ntuple(_ -> value, Val(D))
    end
    # A periodic singleton has no physical edge, regardless of its coefficient.
    return all(d -> op.n[d] == 1 || iszero(axes[d]), 1:D) ? nothing : axes
end

function _mixed_pencil_heat_halo(op::DistributedMixedShockOperators{D,T}, axis) where {D,T}
    pencil = PencilArrays.pencil(op.physical)
    topo = PencilArrays.topology(pencil)
    partition = findfirst(==(axis), PencilArrays.decomposition(pencil))
    partition === nothing && return nothing
    count = size(topo)[partition]
    count == 1 && return nothing
    coords = PencilArrays.coords_local(topo)
    owned = PencilArrays.range_local(pencil, PencilArrays.LogicalOrder())
    cart = PencilArrays.get_comm(pencil)
    ranks = ntuple(2) do side
        direction = side == 1 ? -1 : 1
        peer = Base.setindex(coords, mod1(coords[partition] + direction, count), partition)
        remote = PencilArrays.range_remote(pencil, peer, PencilArrays.LogicalOrder())
        adjacent =
            side == 1 ? last(remote[axis]) == mod1(first(owned[axis]) - 1, op.n[axis]) :
            first(remote[axis]) == mod1(last(owned[axis]) + 1, op.n[axis])
        adjacent && all(d -> d == axis || owned[d] == remote[d], 1:D) || throw(
            ArgumentError("distributed mixed Hall heat faces must border matching pencils"),
        )
        return Int(MPI.Cart_rank(cart, [i - 1 for i in peer]))
    end
    samples = prod(length(owned[d]) for d = 1:D if d != axis)
    words = HybridPlasmaPIC._check_mpi_count(Base.checked_mul(2, samples), "mixed Hall heat plane")
    buffers() = ntuple(_ -> Vector{T}(undef, words), 2)
    return _MixedPencilHeatHalo(ranks, buffers(), buffers())
end

_mixed_pencil_conduction_workspace(op, ::Nothing) = nothing
function _mixed_pencil_conduction_workspace(
    op::DistributedMixedShockOperators{D},
    conductivity::Union{NTuple{D},NamedTuple},
) where {D}
    aligned = conductivity isa NamedTuple
    normal, transverse = _mixed_pencil_heat_loss(op, conductivity)
    exact = HybridPlasmaPIC._exact_rational
    rowsum =
        (transverse + normal / exact(op.sbp.H[1]), transverse + 2 * normal / exact(op.sbp.H[2]))
    halos = ntuple(Val(D)) do d
        idle = d == 1 || op.n[d] == 1 || (!aligned && iszero(conductivity[d]))
        idle ? nothing : _mixed_pencil_heat_halo(op, d)
    end
    plane(halo) = length(halo.send[1]) ÷ 2
    pairs(halo) = ntuple(_ -> zeros(Float64, 2 * plane(halo)), 2)
    shape = size(parent(op.stage[1]))
    return _MixedPencilConduction(
        conductivity,
        HybridPlasmaPIC._open_hall_heat_law(op, conductivity),
        ntuple(_ -> fill((0.0, 0.0), shape), Val(D)),
        map(halo -> halo === nothing ? nothing : fill((0.0, 0.0), plane(halo)), halos),
        rowsum,
        halos,
        aligned ?
        map(halo -> halo === nothing ? nothing : (send = pairs(halo), recv = pairs(halo)), halos) :
        nothing,
    )
end

# Normal conductance over a unit face weight and the transverse loss rate of one cell.
_mixed_pencil_heat_loss(op::DistributedMixedShockOperators, conductivity::NamedTuple) =
    HybridPlasmaPIC._open_hall_aligned_heat_loss_coefficients(op, conductivity.parallel)
function _mixed_pencil_heat_loss(
    op::DistributedMixedShockOperators{D},
    conductivity::NTuple{D},
) where {D}
    exact = HybridPlasmaPIC._exact_rational
    rates = ntuple(Val(D)) do d
        op.n[d] == 1 ? zero(Rational{BigInt}) : exact(conductivity[d]) / exact(op.dx[d])
    end
    return rates[1], 2 * sum(rates[d] / exact(op.dx[d]) for d = 2:D)
end

_mixed_pencil_thermostat(op, ::Nothing) = nothing
function _mixed_pencil_thermostat(op, configuration)
    pencil = PencilArrays.pencil(op.physical)
    owned = PencilArrays.range_local(pencil, PencilArrays.LogicalOrder())
    local_profile(value::Real) = value
    local_profile(value::Array) = view(value, owned...)
    digest = _mixed_pencil_thermostat_digest(configuration)
    return (;
        configuration,
        owned,
        digest,
        rate = local_profile(configuration.rate),
        temperature = local_profile(configuration.temperature),
    )
end

_mixed_pencil_thermostat_digest(configuration) =
    Tuple(HybridPlasmaPIC.SHA.sha256(HybridPlasmaPIC._serialize_mpi_payload(configuration)))
_mixed_pencil_thermostat_key(::Nothing, op) = nothing
function _mixed_pencil_thermostat_key(thermostat, op)
    owned = PencilArrays.range_local(PencilArrays.pencil(op.physical), PencilArrays.LogicalOrder())
    thermostat.owned == owned ||
        throw(ArgumentError("mixed Hall thermostat belongs to different owned logical ranges"))
    return thermostat.digest
end

_mixed_pencil_thermostat_config(::Nothing) = nothing
_mixed_pencil_thermostat_config(thermostat) = thermostat.configuration
_mixed_pencil_has_thermostat(::Nothing) = false
_mixed_pencil_has_thermostat(work::_MixedPencilThermalWork) = work.thermostat !== nothing

_mixed_pencil_thermal_workspace(op, ::Nothing, walls, ::Nothing, ::Nothing, ::Nothing) = nothing
function _mixed_pencil_thermal_workspace(
    op::DistributedMixedShockOperators{D},
    faces::Tuple,
    walls,
    bath_faces,
    conductivity,
    thermostat,
) where {D}
    field() = HybridPlasmaPIC.distributed_field(op)
    conduction = _mixed_pencil_conduction_workspace(op, conductivity)
    return _MixedPencilThermalWork(
        faces,
        walls,
        bath_faces,
        conduction,
        _mixed_pencil_thermostat(op, thermostat),
        field(),
        ntuple(_ -> field(), 4),
        ntuple(_ -> field(), D),
        field(),
    )
end

_mixed_pencil_conduction_storage(::Nothing, op) = ()
function _mixed_pencil_conduction_storage(work::_MixedPencilConduction, op)
    shape = size(parent(op.stage[1]))
    all(edge -> size(edge) == shape, work.transfer) || throw(
        DimensionMismatch("distributed mixed Hall diffusion workspace has the wrong owned shape"),
    )
    arrays = work.transfer
    for (d, halo) in enumerate(work.halos)
        halo === nothing && continue
        plane = prod(shape) ÷ shape[d]
        buffers = (halo.send..., halo.recv...)
        if work.samples !== nothing
            samples = work.samples[d]
            buffers = (buffers..., samples.send..., samples.recv...)
        end
        length(work.below[d]) == plane && all(a -> length(a) == 2 * plane, buffers) ||
            throw(DimensionMismatch("distributed mixed Hall heat halo storage changed size"))
        arrays = (arrays..., work.below[d], buffers...)
    end
    return arrays
end

function _mixed_pencil_finite_bath_violation(faces, h, op)
    _mixed_pencil_finite_bath(faces) || return nothing
    Q = HybridPlasmaPIC._exact_rational
    measure = Q(h) * prod(Q, Base.tail(op.dx)) * op.transverse_count
    for (side, face) in enumerate(faces)
        HybridPlasmaPIC._open_hall_finite_bath(face) || continue
        measure * Q(face.coefficient) < Q(face.heat_capacity) || return (; bath_face = side)
    end
    return nothing
end

# Return the first owned node whose explicit conduction or Robin exchange
# bound fails for duration `h`, or `nothing` when every owned node is admitted.
function _mixed_pencil_conduction_violation(
    work,
    bath_faces,
    density,
    gamma,
    h,
    op,
    thermostat = nothing,
)
    robin = _mixed_pencil_robin(bath_faces)
    work === nothing && !robin && thermostat === nothing && return nothing
    exact = HybridPlasmaPIC._exact_rational
    duration = exact(h)
    scale = duration * (exact(gamma) - 1)
    z = zero(Rational{BigInt})
    edge, interior = work === nothing ? (z, z) : work.rowsum
    low = high = edge
    if robin
        row(face, weight) =
            HybridPlasmaPIC._open_hall_robin_heat(face) ? exact(face.coefficient) / exact(weight) :
            z
        low += row(first(bath_faces), first(op.sbp.H))
        high += row(last(bath_faces), last(op.sbp.H))
    end
    thresholds = (scale * low, scale * interior, scale * high)
    strict = thermostat !== nothing || robin || (work !== nothing && work.samples !== nothing)
    region(I) = I[1] == 1 ? 1 : I[1] == op.n[1] ? 3 : 2
    if thermostat === nothing && !isempty(density)
        # The lowest density of each region decides. Only a violation needs its index.
        lowest = fill(typemax(eltype(density)), 3)
        for I in CartesianIndices(density)
            k = region(I)
            lowest[k] = min(lowest[k], density[I])
        end
        admitted = all(zip(lowest, thresholds)) do (value, threshold)
            strict ? exact(value) > threshold : exact(value) >= threshold
        end
        admitted && return _mixed_pencil_finite_bath_violation(bath_faces, h, op)
    end
    for I in CartesianIndices(density)
        value, threshold = exact(density[I]), thresholds[region(I)]
        if thermostat !== nothing
            threshold +=
                duration * value * HybridPlasmaPIC._open_hall_thermostat_rate(thermostat, I)
        end
        (strict ? value > threshold : value >= threshold) || return I
    end
    return _mixed_pencil_finite_bath_violation(bath_faces, h, op)
end

function _mixed_pencil_conduction_gate(
    work,
    bath_faces,
    density,
    gamma,
    h,
    op,
    thermostat = nothing,
)
    violation =
        _mixed_pencil_conduction_violation(work, bath_faces, density, gamma, h, op, thermostat)
    violation === nothing && return nothing
    if violation isa NamedTuple
        throw(
            ArgumentError(
                "distributed mixed Hall finite bath face $(violation.bath_face) exceeds its explicit timestep bound",
            ),
        )
    end
    throw(
        ArgumentError(
            "distributed mixed Hall electron heat exchange exceeds its explicit timestep bound at owned index $violation",
        ),
    )
end

_mixed_pencil_thermal_arrays(::Nothing) = ()
_mixed_pencil_thermal_arrays(w::_MixedPencilThermalWork) =
    (w.stage, w.rates..., w.flux..., w.divergence)
_mixed_pencil_thermal_stage(::Nothing) = nothing
_mixed_pencil_thermal_stage(w::_MixedPencilThermalWork) = w.stage
_mixed_pencil_thermal_rates(::Nothing) = (nothing, nothing, nothing, nothing)
_mixed_pencil_thermal_rates(w::_MixedPencilThermalWork) = w.rates

_mixed_pencil_prepare_conduction!(::Nothing, pressure, density) = nothing
function _mixed_pencil_prepare_conduction!(conduction::_MixedPencilConduction, pressure, density)
    for (d, halo) in enumerate(conduction.halos)
        halo === nothing && continue
        for (side, edge) in enumerate((first(axes(pressure, d)), last(axes(pressure, d))))
            pe = selectdim(pressure, d, edge)
            ne = selectdim(density, d, edge)
            buffer = halo.send[side]
            for (i, I) in enumerate(CartesianIndices(pe))
                buffer[2*i-1] = pe[I]
                buffer[2*i] = ne[I]
            end
        end
    end
    return nothing
end

_mixed_pencil_exchange_heat!(::Nothing, op) = true
function _mixed_pencil_exchange_heat!(conduction::_MixedPencilConduction, op)
    send = map(halo -> halo === nothing ? nothing : halo.send, conduction.halos)
    recv = map(halo -> halo === nothing ? nothing : halo.recv, conduction.halos)
    return _mixed_pencil_exchange_heat_planes!(recv, send, conduction.halos, op, 0)
end

function _mixed_pencil_exchange_heat_planes!(recv, send, halos, op, tag_offset)
    cart = PencilArrays.get_comm(PencilArrays.pencil(op.physical))
    complete = true
    for (d, halo) in enumerate(halos)
        halo === nothing && continue
        for side = 1:2
            opposite = 3 - side
            tag = tag_offset + 2 * (d - 1) + side
            received = recv[d][opposite]
            _, status = MPI.Sendrecv!(
                send[d][side],
                received,
                cart,
                MPI.Status;
                dest = halo.ranks[side],
                source = halo.ranks[opposite],
                sendtag = tag,
                recvtag = tag,
            )
            complete &= MPI.Get_count(status, eltype(received)) == length(received)
        end
    end
    return complete
end

# Add the half of every split edge that the other owner sampled. Both owners add the same
# two pairs, and the sum does not depend on their order.
function _mixed_pencil_exchange_heat_samples!(work::_MixedPencilConduction, op)
    for (d, halo) in enumerate(work.halos)
        halo === nothing && continue
        lower, upper = work.samples[d].send
        for (slot, pair) in enumerate(work.below[d])
            lower[2*slot-1], lower[2*slot] = pair
        end
        edges = work.transfer[d]
        for (slot, pair) in enumerate(selectdim(edges, d, size(edges, d)))
            upper[2*slot-1], upper[2*slot] = pair
        end
    end
    send = map(samples -> samples === nothing ? nothing : samples.send, work.samples)
    recv = map(samples -> samples === nothing ? nothing : samples.recv, work.samples)
    complete = _mixed_pencil_exchange_heat_planes!(recv, send, work.halos, op, 2 * length(op.n))
    for (d, halo) in enumerate(work.halos)
        halo === nothing && continue
        lower, upper = work.samples[d].recv
        below = work.below[d]
        for slot in eachindex(below)
            remote = (lower[2*slot-1], lower[2*slot])
            below[slot] = HybridPlasmaPIC._dd_add(below[slot], remote)
        end
        edges = work.transfer[d]
        plane = selectdim(edges, d, size(edges, d))
        for (slot, I) in enumerate(CartesianIndices(plane))
            remote = (upper[2*slot-1], upper[2*slot])
            plane[I] = HybridPlasmaPIC._dd_add(plane[I], remote)
        end
    end
    return complete
end

# Exact heat through the split edges as this process sees it. Both owners of an edge
# count it with opposite signs, so the sum over all processes must vanish.
function _mixed_pencil_split_heat(work::_MixedPencilConduction)
    total = HybridPlasmaPIC._ExactPairSum()
    for (d, halo) in enumerate(work.halos)
        halo === nothing && continue
        edges = work.transfer[d]
        foreach(
            pair -> HybridPlasmaPIC._add_pair!(total, pair),
            selectdim(edges, d, size(edges, d)),
        )
        foreach(pair -> HybridPlasmaPIC._add_pair!(total, (-pair[1], -pair[2])), work.below[d])
    end
    return HybridPlasmaPIC._exact_rational(total)
end

_mixed_pencil_thermal_rate!(::Nothing, args...) = nothing
function _mixed_pencil_thermal_rate!(
    work::_MixedPencilThermalWork,
    out,
    n,
    ui,
    B,
    hall,
    physics,
    op::DistributedMixedShockOperators{D,T},
    source_time,
    bath_energy,
) where {D,T}
    # The Ohm stage has already admitted and stored this pressure, its
    # spatial gradient, the same-stage current, and the density reciprocal.
    stage = (
        pressure = parent(hall.pe),
        density = parent(n),
        ions = map(parent, ui),
        currents = map(parent, hall.J),
        reciprocal = parent(hall.ninv),
        gradients = map(parent, hall.gradp),
        flux = map(parent, work.flux),
        divergence = parent(work.divergence),
    )
    conduction = work.conduction
    prepared = _mixed_pencil_defer(nothing) do
        for d = 1:D, I in CartesianIndices(stage.pressure)
            value = HybridPlasmaPIC._open_hall_pressure_flux(
                stage.pressure[I],
                stage.ions[d][I],
                stage.currents[d][I],
                stage.reciprocal[I],
            )
            isfinite(value) || throw(
                HybridPlasmaPIC._OpenHallRetry(
                    :pressure_flux_range,
                    "mixed Hall electron pressure flux exceeds grid range at axis $d, owned index $I",
                ),
            )
            stage.flux[d][I] = value
        end
        _mixed_pencil_prepare_conduction!(conduction, stage.pressure, stage.density)
    end
    sizes = _mixed_pencil_reduce(
        prepared,
        map(_mixed_pencil_magnitude, Base.tail(work.flux)),
        op,
        _MIXED_PENCIL_ADVANCE,
        "electron pressure flux",
    )
    diverged = _mixed_pencil_divergence!(nothing, work.divergence, work.flux, op, max(sizes...))
    heat_received = _mixed_pencil_exchange_heat!(conduction, op)
    edges() = _mixed_pencil_heat_edges!(conduction, stage, map(parent, B), heat_received)
    z = zero(Rational{BigInt})
    aligned = conduction !== nothing && conduction.samples !== nothing
    sampled, heated = aligned ? _mixed_pencil_attempt(edges, diverged, z) : (z, diverged)
    samples_received = !aligned || _mixed_pencil_exchange_heat_samples!(conduction, op)
    bath, thermostat = work.bath_faces, work.thermostat
    heat_zeros = bath === nothing ? () : (z, z, z, z, z, z, z, z)
    conduction_zeros = conduction === nothing ? () : (z, z, z, z)
    thermostat_zeros = thermostat === nothing ? () : (z, z, z)
    zero_receipt = (z, z, z, z, heat_zeros..., conduction_zeros..., thermostat_zeros...)
    totals = _pencil_exact_sum(
        op.comm,
        _MIXED_PENCIL_ADVANCE,
        "owned electron pressure rate and work",
        "global electron pressure work",
        zero_receipt,
        (a, b) -> map(+, a, b),
    ) do
        heated === nothing || throw(heated)
        samples_received || _mixed_pencil_truncated_heat()
        created = aligned ? sampled : edges()
        constants = HybridPlasmaPIC._open_hall_rate_constants(
            op,
            physics.closure.γ,
            work.faces,
            work.walls,
        )
        owned = HybridPlasmaPIC._open_hall_pressure_cells!(
            parent(out),
            stage,
            constants,
            conduction === nothing ? nothing : conduction.transfer,
            conduction === nothing ? nothing : conduction.below,
            bath,
            HybridPlasmaPIC._open_hall_bath_stage_faces(
                bath,
                constants.area,
                source_time,
                bath_energy,
            ),
            thermostat,
        )
        result = (owned.power, owned.work, owned.faces...)
        if owned.bath !== nothing
            ledger = owned.bath
            result = (
                result...,
                ledger.inward...,
                ledger.outward...,
                ledger.represented_inward...,
                ledger.ideal_joint_entropy,
                ledger.represented_joint_entropy,
            )
        end
        if owned.conduction !== nothing
            result = (
                result...,
                _mixed_pencil_split_heat(conduction),
                created,
                owned.conduction.energy,
                owned.conduction.entropy,
            )
        end
        owned.thermostat === nothing && return result
        relaxed = owned.thermostat
        return (result..., relaxed.heating, relaxed.cooling, relaxed.represented)
    end
    power, pressure_work, lower, upper = totals
    bath_ledger =
        bath === nothing ? nothing :
        HybridPlasmaPIC._OpenHallBathLedger(
            (totals[5], totals[6]),
            (totals[7], totals[8]),
            (totals[9], totals[10]),
            totals[11],
            totals[12],
        )
    conduction_ledger = if conduction === nothing
        nothing
    else
        offset = length(totals) - length(thermostat_zeros) - 4
        edge_power, ideal_entropy, represented_conduction, represented_entropy =
            ntuple(i -> totals[offset+i], Val(4))
        iszero(edge_power) &&
            ideal_entropy >= 0 &&
            (
                !iszero(ideal_entropy) ||
                (iszero(represented_conduction) && iszero(represented_entropy))
            ) || throw(
            ArgumentError(
                "distributed mixed Hall conductive edges violate their exact energy or entropy balance",
            ),
        )
        HybridPlasmaPIC._OpenHallConductionLedger(
            represented_conduction,
            ideal_entropy,
            represented_entropy,
        )
    end
    thermostat_ledger =
        thermostat === nothing ? nothing :
        HybridPlasmaPIC._OpenHallThermostatLedger(totals[end-2], totals[end-1], totals[end])
    return (;
        power,
        pressure_work,
        outward_enthalpy = (lower, upper),
        bath_ledger,
        conduction_ledger,
        thermostat_ledger,
    )
end

_mixed_pencil_truncated_heat() =
    throw(DimensionMismatch("distributed mixed Hall heat exchange truncated a face"))

# Evaluate the owned heat edges and return the entropy they create.
_mixed_pencil_heat_edges!(::Nothing, stage, B, received) = nothing
function _mixed_pencil_heat_edges!(work::_MixedPencilConduction, stage, B, received)
    received || _mixed_pencil_truncated_heat()
    entropy = HybridPlasmaPIC._open_hall_heat_edges!(
        work.transfer,
        work.below,
        work.law,
        stage.pressure,
        stage.density,
        B,
        work.halos,
    )
    return HybridPlasmaPIC._exact_rational(entropy)
end

# One strictly positive RK pressure, unless the stage has already failed.
_mixed_pencil_pressure_affine!(failure, ::Nothing, args...) = failure
function _mixed_pencil_pressure_affine!(
    failure,
    out::PencilArrays.PencilArray{T},
    input,
    h::T,
    divisor,
    rates,
    weights,
) where {T}
    return _mixed_pencil_defer(failure) do
        affine = HybridPlasmaPIC._RK4Affine(h, divisor)
        dst, base = parent(out), parent(input)
        terms = map(parent, rates)
        for i in eachindex(dst, base)
            values = map(rate -> rate[i], terms)
            value = HybridPlasmaPIC._rk4_affine_exact(affine, base[i], values, weights)
            isfinite(value) && value > zero(T) || throw(
                HybridPlasmaPIC._OpenHallRetry(
                    :pressure_positivity,
                    "mixed Hall RK electron pressure must be finite and positive at owned index $i",
                ),
            )
            dst[i] = value
        end
    end
end

_mixed_pencil_thermal_receipt(::Nothing, args...) = nothing
_mixed_pencil_heat_receipt(::Nothing, args...) = nothing
function _mixed_pencil_heat_receipt(faces::Tuple, stages, coefficients, h, op, source_time)
    ledger = HybridPlasmaPIC._open_hall_bath_integral(
        map(stage -> stage.thermal.bath_ledger, stages),
        coefficients,
    )
    return _mixed_pencil_validate_heat_ledger(ledger, faces, h, op, source_time)
end

function _mixed_pencil_validate_heat_ledger(
    ledger,
    faces,
    h,
    op,
    source_time = nothing;
    stage_split = true,
    count::Int = 1,
)
    count > 0 || throw(ArgumentError("mixed Hall heat ledger needs a positive RK4 interval count"))
    exchanged(side) = !iszero(ledger.inward[side]) || !iszero(ledger.outward[side])
    finite_exchange = any(1:2) do side
        exchanged(side) && HybridPlasmaPIC._open_hall_finite_bath(faces[side])
    end
    robin_exchange = any(1:2) do side
        exchanged(side) && HybridPlasmaPIC._open_hall_robin_heat(faces[side])
    end
    iszero(ledger.ideal_joint_entropy) ||
        robin_exchange ||
        throw(ArgumentError("mixed Hall joint entropy requires heat exchange with a Robin bath"))
    all(>=(0), ledger.inward) &&
        all(>=(0), ledger.outward) &&
        ledger.ideal_joint_entropy >= 0 &&
        (finite_exchange || ledger.represented_joint_entropy >= 0) &&
        (!iszero(ledger.ideal_joint_entropy) || iszero(ledger.represented_joint_entropy)) ||
        throw(ArgumentError("mixed Hall boundary heat violates its energy or entropy ledger"))
    exact = HybridPlasmaPIC._exact_rational
    duration = exact(h)
    area = prod(exact, Base.tail(op.dx)) * op.transverse_count
    measure = duration * area
    if iszero(duration)
        all(
            iszero,
            (
                ledger.inward...,
                ledger.outward...,
                ledger.represented_inward...,
                ledger.ideal_joint_entropy,
                ledger.represented_joint_entropy,
            ),
        ) || throw(ArgumentError("mixed Hall heat cannot accrue on an empty interval"))
    end
    for side = 1:2
        face = faces[side]
        inward, outward, represented =
            ledger.inward[side], ledger.outward[side], ledger.represented_inward[side]
        valid = if face === nothing
            all(iszero, (inward, outward, represented))
        elseif HybridPlasmaPIC._open_hall_affine_heat(face)
            source_time isa Rational{BigInt} && isfinite(source_time) && source_time >= 0 ||
                throw(ArgumentError("mixed Hall affine heat ledger needs its exact opening time"))
            flux = face.outward_flux
            first = HybridPlasmaPIC._open_hall_flux_at(flux, source_time)
            last = HybridPlasmaPIC._open_hall_flux_at(flux, source_time + duration)
            net = measure * (first + last) / 2
            # The signed affine integral is exact over any partition. Only the
            # latest step has a replayable sign split: `count` equal RK4
            # intervals of width duration/count, as accepted by the controller.
            directional =
                !stage_split ||
                outward ==
                area * HybridPlasmaPIC._open_hall_affine_outward_quadrature(
                    flux,
                    source_time,
                    duration / count,
                    count,
                )
            outward - inward == net &&
                directional &&
                (first < 0 || last < 0 || (iszero(inward) && represented <= 0)) &&
                (first > 0 || last > 0 || (iszero(outward) && represented >= 0))
        elseif HybridPlasmaPIC._open_hall_prescribed_heat(face)
            ideal = measure * exact(face.outward_flux)
            outward == max(ideal, 0) && inward == max(-ideal, 0) && ideal * represented <= 0
        else
            # Each cell records the difference of rounded rates before and after heating.
            # Monotone rounding can erase a one-way transfer but cannot reverse it.
            (!iszero(ledger.ideal_joint_entropy) || !exchanged(side)) &&
                (inward > 0 || represented <= 0) &&
                (outward > 0 || represented >= 0)
        end
        valid || throw(ArgumentError("mixed Hall stored heat disagrees with its face law"))
    end
    return ledger
end

function _mixed_pencil_thermal_receipt(
    w::_MixedPencilThermalWork,
    input,
    output,
    physics,
    stages,
    h,
    op,
    source_time,
)
    z = zero(Rational{BigInt})
    initial, final = _pencil_exact_sum(
        op.comm,
        _MIXED_PENCIL_ADVANCE,
        "owned electron internal energy",
        "global electron internal energy",
        (z, z),
        (a, b) -> map(+, a, b),
    ) do
        closure = physics.closure
        energy(field) =
            HybridPlasmaPIC._open_hall_electron_internal(op, closure.γ, parent(field))
        (energy(input), energy(output))
    end
    return HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        _MIXED_PENCIL_ADVANCE,
        "electron thermal ledger",
    ) do
        coefficients = _mixed_pencil_rk_weights(h)
        power = sum(coefficients[i] * stages[i].thermal.power for i = 1:4)
        work = sum(coefficients[i] * stages[i].thermal.pressure_work for i = 1:4)
        faces = ntuple(
            side -> sum(coefficients[i] * stages[i].thermal.outward_enthalpy[side] for i = 1:4),
            2,
        )
        bath = _mixed_pencil_heat_receipt(w.bath_faces, stages, coefficients, h, op, source_time)
        thermostat = HybridPlasmaPIC._open_hall_thermostat_integral(
            map(s -> s.thermal.thermostat_ledger, stages),
            coefficients,
        )
        spatial_defect =
            power - work +
            sum(faces) +
            HybridPlasmaPIC._open_hall_external_heat_outward(bath, thermostat)
        delta = final - initial
        ledger = HybridPlasmaPIC._OpenHallThermalLedger(
            delta,
            work,
            faces,
            spatial_defect,
            delta - power,
        )
        HybridPlasmaPIC._open_hall_thermal_ledger_valid(ledger, bath, thermostat)
        report = (energy_before = initial, energy_after = final, ledger = ledger)
        conduction = HybridPlasmaPIC._open_hall_conduction_integral(
            map(s -> s.thermal.conduction_ledger, stages),
            coefficients,
        )
        conduction === nothing || (report = merge(report, (; conduction)))
        thermostat === nothing || (report = merge(report, (; thermostat)))
        bath === nothing && return report
        outward = map(-, bath.outward, bath.inward)
        boundary_heat = (
            ideal_outward = outward,
            represented_inward = bath.represented_inward,
            storage_defect = map(+, outward, bath.represented_inward),
        )
        if _mixed_pencil_directional_heat(w.bath_faces)
            boundary_heat = merge(
                boundary_heat,
                (
                    ideal_inward = bath.inward,
                    ideal_removed = bath.outward,
                    ideal_joint_entropy = bath.ideal_joint_entropy,
                    represented_joint_entropy = bath.represented_joint_entropy,
                ),
            )
        end
        return merge(report, (; boundary_heat))
    end
end
