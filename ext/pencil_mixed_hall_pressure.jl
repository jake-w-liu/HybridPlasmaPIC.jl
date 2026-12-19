struct _MixedPencilHeatHalo{T}
    ranks::NTuple{2,Int}
    send::NTuple{2,Vector{T}}
    recv::NTuple{2,Vector{T}}
end

struct _MixedPencilConduction{D,C,F,H,P}
    conductivity::C
    temperature::Array{Rational{BigInt},D}
    power::Array{Rational{BigInt},D}
    conductance::F
    rowsum::NTuple{2,Rational{BigInt}}
    halos::H
    remote_power::P
end

struct _MixedPencilThermalWork{D,T,R,H,C,S}
    faces::NTuple{2,T}
    bath_faces::H
    conduction::C
    thermostat::S
    stage::R
    rates::NTuple{4,R}
    flux::NTuple{D,R}
    divergence::R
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
    conductivity::NTuple{D},
) where {D}
    exact = HybridPlasmaPIC._exact_rational
    spacing = map(exact, op.dx)
    area = prod(Base.tail(spacing))
    norm = (exact(op.sbp.H[1]), exact(op.sbp.H[2]))
    coefficients = ntuple(Val(D)) do d
        op.n[d] == 1 ? zero(Rational{BigInt}) : exact(conductivity[d])
    end
    conductance = ntuple(Val(D)) do d
        if d == 1
            axial = area * coefficients[1] / spacing[1]
            return (axial, axial)
        end
        metric = area * (coefficients[d] / spacing[d]^2)
        return map(H -> H * metric, norm)
    end
    transverse = 2 * sum(coefficients[d] / spacing[d]^2 for d = 2:D)
    rowsum = (
        transverse + coefficients[1] / (spacing[1] * norm[1]),
        transverse + 2 * coefficients[1] / (spacing[1] * norm[2]),
    )
    halos = ntuple(Val(D)) do d
        d == 1 || iszero(coefficients[d]) ? nothing : _mixed_pencil_heat_halo(op, d)
    end
    shape = size(parent(op.stage[1]))
    return _MixedPencilConduction(
        conductivity,
        zeros(Rational{BigInt}, shape),
        zeros(Rational{BigInt}, shape),
        conductance,
        rowsum,
        halos,
        nothing,
    )
end

function _mixed_pencil_conduction_workspace(
    op::DistributedMixedShockOperators{D},
    conductivity::NamedTuple,
) where {D}
    exact = HybridPlasmaPIC._exact_rational
    normal, transverse =
        HybridPlasmaPIC._open_hall_aligned_heat_loss_coefficients(op, conductivity.parallel)
    rowsum =
        (transverse + normal / exact(op.sbp.H[1]), transverse + 2 * normal / exact(op.sbp.H[2]))
    halos = ntuple(Val(D)) do d
        d == 1 || op.n[d] == 1 ? nothing : _mixed_pencil_heat_halo(op, d)
    end
    remote_power = map(halos) do halo
        halo === nothing ? nothing : ntuple(_ -> zeros(Rational{BigInt}, length(halo.send[1]) ÷ 2), 2)
    end
    shape = size(parent(op.stage[1]))
    return _MixedPencilConduction(
        conductivity,
        zeros(Rational{BigInt}, shape),
        zeros(Rational{BigInt}, shape),
        nothing,
        rowsum,
        halos,
        remote_power,
    )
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

_mixed_pencil_thermal_workspace(op, ::Nothing, ::Nothing, ::Nothing, ::Nothing) = nothing
function _mixed_pencil_thermal_workspace(
    op::DistributedMixedShockOperators{D},
    faces::Tuple,
    bath_faces,
    conductivity,
    thermostat,
) where {D}
    field() = HybridPlasmaPIC.distributed_field(op)
    conduction = _mixed_pencil_conduction_workspace(op, conductivity)
    return _MixedPencilThermalWork(
        faces,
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
    size(work.temperature) == size(work.power) == size(parent(op.stage[1])) || throw(
        DimensionMismatch("distributed mixed Hall diffusion workspace has the wrong owned shape"),
    )
    arrays = (work.temperature, work.power)
    for (d, halo) in enumerate(work.halos)
        halo === nothing && continue
        words = 2 * (length(work.temperature) ÷ size(work.temperature, d))
        all(a -> length(a) == words, (halo.send..., halo.recv...)) ||
            throw(DimensionMismatch("distributed mixed Hall heat halo storage changed size"))
        arrays = (arrays..., halo.send..., halo.recv...)
        if work.remote_power !== nothing
            power = work.remote_power[d]
            all(a -> length(a) == words ÷ 2, power) ||
                throw(DimensionMismatch("distributed mixed Hall transpose heat halo changed size"))
            arrays = (arrays..., power...)
        end
    end
    return arrays
end

@inline _mixed_pencil_x_region(i, n) = HybridPlasmaPIC._open_hall_end_node(i, n) ? 1 : 2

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
    strict = thermostat !== nothing || robin || (work !== nothing && work.remote_power !== nothing)
    for I in CartesianIndices(density)
        region = I[1] == 1 ? 1 : I[1] == op.n[1] ? 3 : 2
        value, threshold = exact(density[I]), thresholds[region]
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
    exact = HybridPlasmaPIC._exact_rational
    temperature = conduction.temperature
    for i in eachindex(temperature, pressure, density)
        temperature[i] = exact(pressure[i]) / exact(density[i])
    end
    fill!(conduction.power, zero(eltype(temperature)))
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

function _mixed_pencil_conductive_edges!(conduction::_MixedPencilConduction{D}, op) where {D}
    exact = HybridPlasmaPIC._exact_rational
    temperature, power = conduction.temperature, conduction.power
    heat_term = HybridPlasmaPIC._open_hall_heat_term
    entropy = zero(eltype(power))
    for d = 1:D
        faces = conduction.conductance[d]
        iszero(first(faces)) && continue
        halo = conduction.halos[d]
        last_owned = size(power, d)
        increment = CartesianIndex(ntuple(i -> Int(i == d), Val(D)))
        for I in CartesianIndices(power)
            J = if I[d] < last_owned
                I + increment
            elseif d == 1 || halo !== nothing
                continue
            else
                CartesianIndex(Base.setindex(Tuple(I), 1, d))
            end
            left, right = temperature[I], temperature[J]
            jump = right - left
            iszero(jump) && continue
            region = _mixed_pencil_x_region(I[1], op.n[1])
            transfer = heat_term(faces[region] * jump)
            power[I] += transfer
            power[J] -= transfer
            entropy += heat_term(transfer * jump / (left * right))
        end
        halo === nothing && continue
        for (side, edge) in enumerate((1, last_owned))
            owned_temperature = selectdim(temperature, d, edge)
            owned_power = selectdim(power, d, edge)
            received = halo.recv[side]
            for (i, I) in enumerate(CartesianIndices(owned_temperature))
                remote = exact(received[2*i-1]) / exact(received[2*i])
                local_temperature = owned_temperature[I]
                jump = remote - local_temperature
                iszero(jump) && continue
                region = _mixed_pencil_x_region(I[1], op.n[1])
                transfer = heat_term(faces[region] * jump)
                owned_power[I] += transfer
                # The opposite owner adds the opposite power. The + side
                # alone counts entropy for the oriented periodic edge.
                if side == 2
                    entropy += heat_term(transfer * jump / (local_temperature * remote))
                end
            end
        end
    end
    return entropy
end

@inline function _mixed_pencil_aligned_edge(work, I, d, direction, n, inverse_spacing, face_indices)
    z = zero(Rational{BigInt})
    n[d] == 1 && return (node = I, side = 0, slot = 0, weight = z, gradient = z)
    direction = HybridPlasmaPIC._open_hall_heat_direction(I[d], n[d], d, direction)
    temperature = work.temperature
    j = I[d] + direction
    count = size(temperature, d)
    halo = work.halos[d]
    if halo === nothing || 1 <= j <= count
        index = j < 1 ? count : j > count ? 1 : j
        node = CartesianIndex(Base.setindex(Tuple(I), index, d))
        right = temperature[node]
        side, slot = 0, 0
    else
        side = j < 1 ? 1 : 2
        face = face_indices[d]
        slot = face[ntuple(k -> I[k < d ? k : k + 1], ndims(face))...]
        received = halo.recv[side]
        Q = HybridPlasmaPIC._exact_rational
        right = Q(received[2*slot-1]) / Q(received[2*slot])
        node = I
    end
    factors = HybridPlasmaPIC._open_hall_entropy_edge(
        temperature[I],
        right,
        direction,
        inverse_spacing[d],
    )
    return (; node, side, slot, factors...)
end

function _mixed_pencil_aligned_edges!(work::_MixedPencilConduction{D}, pressure, B, op) where {D}
    temperature, power = work.temperature, work.power
    for faces in work.remote_power
        faces === nothing && continue
        foreach(face -> fill!(face, 0), faces)
    end
    face_indices = ntuple(Val(D)) do d
        LinearIndices(axes(selectdim(temperature, d, 1)))
    end
    Q = HybridPlasmaPIC._exact_rational
    spacing = map(Q, op.dx)
    inverse_spacing = map(inv, spacing)
    weights = map(Q, op.sbp.H)
    area_half = prod(Base.tail(spacing)) / 2
    coefficients = HybridPlasmaPIC._open_hall_aligned_coefficients(work.conductivity)
    limit = HybridPlasmaPIC._open_hall_heat_limit(work.conductivity)
    field = map(parent, B)
    T = eltype(op.L)
    heat_term = HybridPlasmaPIC._open_hall_heat_term
    entropy = zero(Rational{BigInt})
    for I in CartesianIndices(temperature)
        samples = map((-1, 1)) do direction
            ntuple(Val(D)) do d
                _mixed_pencil_aligned_edge(work, I, d, direction, op.n, inverse_spacing, face_indices)
            end
        end
        any(edges -> any(edge -> !iszero(edge.gradient), edges), samples) || continue
        tensor =
            HybridPlasmaPIC._open_hall_aligned_tensor(T, temperature[I], field, I, coefficients)
        half_volume = area_half * weights[I[1]]
        cap =
            limit === nothing ? nothing :
            HybridPlasmaPIC._open_hall_heat_cap(T, limit, pressure[I], temperature[I])
        for edges in samples
            fluxes = HybridPlasmaPIC._open_hall_aligned_fluxes(edges, tensor, half_volume)
            if cap !== nothing
                fluxes = HybridPlasmaPIC._open_hall_limited_fluxes(
                    edges,
                    fluxes,
                    half_volume,
                    spacing,
                    cap,
                )
            end
            for d = 1:D
                edge = edges[d]
                iszero(edge.weight) && continue
                flux = fluxes[d]
                transfer = heat_term(edge.weight * flux)
                power[I] += transfer
                if iszero(edge.side)
                    power[edge.node] -= transfer
                else
                    work.remote_power[d][edge.side][edge.slot] -= transfer
                end
                entropy += heat_term(edge.gradient * flux)
            end
        end
    end
    return entropy
end

function _mixed_pencil_exchange_aligned_power!(work::_MixedPencilConduction{D}, op) where {D}
    all(isnothing, work.halos) && return nothing
    comm, context = op.comm, _MIXED_PENCIL_ADVANCE
    send, sizes, incoming =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "transpose heat packing") do
            payload = map(work.remote_power) do faces
                faces === nothing && return nothing
                map(faces) do plane
                    all(iszero, plane) ? UInt8[] : HybridPlasmaPIC._serialize_mpi_payload(plane)
                end
            end
            counts = map(payload) do faces
                faces === nothing && return nothing
                map(
                    plane -> [
                        HybridPlasmaPIC._check_mpi_count(length(plane), "transpose heat plane"),
                    ],
                    faces,
                )
            end
            receive_counts = map(sizes -> sizes === nothing ? nothing : (Cint[0], Cint[0]), counts)
            payload, counts, receive_counts
        end
    counts_match = _mixed_pencil_exchange_heat_planes!(incoming, sizes, work.halos, op, 2 * D)
    recv =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "transpose heat receive allocation") do
            counts_match || throw(
                DimensionMismatch("distributed mixed Hall heat exchange truncated a plane count"),
            )
            map(incoming) do sides
                sides === nothing && return nothing
                map(sides) do count
                    n = HybridPlasmaPIC._check_mpi_count(
                        only(count),
                        "received transpose heat plane",
                    )
                    Vector{UInt8}(undef, Int(n))
                end
            end
        end
    planes_match = _mixed_pencil_exchange_heat_planes!(recv, send, work.halos, op, 4 * D)
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "transpose heat receipt") do
        planes_match || throw(
            DimensionMismatch("distributed mixed Hall heat exchange truncated a transpose plane"),
        )
        for (d, sides) in enumerate(recv)
            sides === nothing && continue
            for (side, edge) in enumerate((1, size(work.power, d)))
                bytes = sides[side]
                isempty(bytes) && continue
                delta = HybridPlasmaPIC._deserialize_mpi_payload(Vector{Rational{BigInt}}, bytes)
                plane = selectdim(work.power, d, edge)
                length(delta) == length(plane) && all(isfinite, delta) || throw(
                    DimensionMismatch(
                        "distributed mixed Hall transpose heat plane has invalid entries",
                    ),
                )
                for (i, I) in enumerate(CartesianIndices(plane))
                    plane[I] += delta[i]
                end
            end
        end
        nothing
    end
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
    pressure = parent(hall.pe)
    ions, current, gradp = map(parent, ui), map(parent, hall.J), map(parent, hall.gradp)
    density, reciprocal = parent(n), parent(hall.ninv)
    flux = map(parent, work.flux)
    electron = HybridPlasmaPIC._open_hall_electron_velocity
    conduction = work.conduction
    HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        _MIXED_PENCIL_ADVANCE,
        "electron pressure flux",
    ) do
        for d = 1:D, I in CartesianIndices(pressure)
            value = HybridPlasmaPIC._open_hall_pressure_flux(
                pressure[I],
                ions[d][I],
                current[d][I],
                reciprocal[I],
            )
            isfinite(value) || throw(
                HybridPlasmaPIC._OpenHallRetry(
                    :pressure_flux_range,
                    "mixed Hall electron pressure flux exceeds grid range at axis $d, owned index $I",
                ),
            )
            flux[d][I] = value
        end
        _mixed_pencil_prepare_conduction!(conduction, pressure, density)
    end
    _mixed_pencil_divergence!(work.divergence, work.flux, op)
    heat_received = _mixed_pencil_exchange_heat!(conduction, op)
    aligned = conduction !== nothing && conduction.remote_power !== nothing
    aligned_entropy = if aligned
        entropy = HybridPlasmaPIC._mpi_collective_stage(
            op.comm,
            _MIXED_PENCIL_ADVANCE,
            "owned aligned heat",
        ) do
            heat_received || throw(
                DimensionMismatch("distributed mixed Hall heat exchange truncated a face"),
            )
            _mixed_pencil_aligned_edges!(conduction, pressure, B, op)
        end
        _mixed_pencil_exchange_aligned_power!(conduction, op)
        entropy
    else
        nothing
    end
    exact = HybridPlasmaPIC._exact_rational
    heat_term = HybridPlasmaPIC._open_hall_heat_term
    z = zero(Rational{BigInt})
    bath = work.bath_faces
    heat_zeros = bath === nothing ? () : (z, z, z, z, z, z, z, z)
    conduction_zeros = conduction === nothing ? () : (z, z, z, z)
    thermostat = work.thermostat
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
        heat_received ||
            throw(DimensionMismatch("distributed mixed Hall heat exchange truncated a face"))
        ideal_entropy = if conduction === nothing
            z
        elseif aligned
            aligned_entropy
        else
            _mixed_pencil_conductive_edges!(conduction, op)
        end
        gamma = exact(physics.closure.γ)
        gamma_minus_one = gamma - 1
        area = prod(exact, Base.tail(op.dx))
        enthalpy = area * gamma / gamma_minus_one
        weights = map(exact, op.sbp.H)
        bath_faces =
            HybridPlasmaPIC._open_hall_bath_stage_faces(bath, area, source_time, bath_energy)
        divergence = parent(work.divergence)
        rate_out = parent(out)
        sums = HybridPlasmaPIC._OpenHallPressureSums()
        faces = bath_inward = bath_outward = bath_represented = (z, z)
        bath_ideal_entropy = bath_represented_entropy = z
        thermostat_heat = thermostat_cool = thermostat_represented = z
        net_edge_power = represented_conduction = represented_entropy = z
        for I in CartesianIndices(pressure)
            side = I[1] == 1 ? 1 : I[1] == op.n[1] ? 2 : 0
            qinv = reciprocal[I]
            row = (
                ntuple(d -> ions[d][I], Val(D)),
                ntuple(d -> current[d][I], Val(D)),
                qinv,
                ntuple(d -> gradp[d][I], Val(D)),
            )
            if side == 0 &&
               thermostat === nothing &&
               (conduction === nothing || iszero(conduction.power[I]))
                value, certified = HybridPlasmaPIC._open_hall_certified_rate(
                    physics.closure.γ,
                    divergence[I],
                    row...,
                )
                if certified
                    rate_out[I] = value
                    HybridPlasmaPIC._open_hall_add_pressure!(sums, false, row..., value)
                    continue
                end
            end
            weight = weights[I[1]]
            volume = area * weight
            ue = ntuple(d -> electron(ions[d][I], current[d][I], qinv), Val(D))
            work_row = sum(ue[d] * exact(gradp[d][I]) for d = 1:D)
            rate = HybridPlasmaPIC._open_hall_advective_pressure_rate(
                gamma,
                gamma_minus_one,
                divergence[I],
                work_row,
            )
            if side != 0
                normal = side == 1 ? -1 : 1
                correction, trace = HybridPlasmaPIC._open_hall_upwind_pressure(
                    gamma,
                    ue[1],
                    pressure[I],
                    work.faces[side],
                    flux[1][I],
                    weight,
                    normal,
                )
                rate += correction
                faces = Base.setindex(faces, faces[side] + enthalpy * trace, side)
            end
            represented = HybridPlasmaPIC._from_exact(T, rate)
            isfinite(represented) || throw(
                HybridPlasmaPIC._OpenHallRetry(
                    :pressure_rate_range,
                    "mixed Hall electron pressure rate exceeds grid range at owned index $I",
                ),
            )
            if conduction !== nothing && !iszero(conduction.power[I])
                conductive_power = conduction.power[I]
                net_edge_power += conductive_power
                rate += gamma_minus_one * conductive_power / volume
                combined = HybridPlasmaPIC._from_exact(T, rate)
                isfinite(combined) || throw(
                    HybridPlasmaPIC._OpenHallRetry(
                        :conductive_rate_range,
                        "mixed Hall electron pressure rate with conduction exceeds grid range at owned index $I",
                    ),
                )
                transfer = volume * (exact(combined) - exact(represented)) / gamma_minus_one
                represented_conduction += transfer
                represented_entropy += heat_term(transfer / conduction.temperature[I])
                represented = combined
            end
            if bath_faces !== nothing && side != 0
                face = bath_faces[side]
                if face !== nothing
                    temperature = conduction === nothing ? nothing : conduction.temperature[I]
                    inward, affinity = HybridPlasmaPIC._open_hall_bath_stage_power(
                        face,
                        pressure[I],
                        density[I],
                        temperature,
                    )
                    if !iszero(inward)
                        rate += gamma_minus_one * inward / volume
                        combined = HybridPlasmaPIC._from_exact(T, rate)
                        isfinite(combined) || throw(
                            HybridPlasmaPIC._OpenHallRetry(
                                :bath_rate_range,
                                "mixed Hall electron pressure rate with boundary heat exceeds grid range at owned index $I",
                            ),
                        )
                        transfer =
                            volume * (exact(combined) - exact(represented)) / gamma_minus_one
                        bath_inward =
                            Base.setindex(bath_inward, bath_inward[side] + max(inward, 0), side)
                        bath_outward = Base.setindex(
                            bath_outward,
                            bath_outward[side] + max(-inward, 0),
                            side,
                        )
                        bath_represented = Base.setindex(
                            bath_represented,
                            bath_represented[side] + transfer,
                            side,
                        )
                        if !iszero(affinity)
                            bath_ideal_entropy += heat_term(inward * affinity)
                            bath_represented_entropy += heat_term(transfer * affinity)
                            if HybridPlasmaPIC._open_hall_finite_bath(bath[side])
                                # The bath loses ideal heat, while the pressure
                                # receives the represented source increment.
                                bath_represented_entropy +=
                                    heat_term((transfer - inward) * face.reciprocal)
                            end
                        end
                        represented = combined
                    end
                end
            end
            if thermostat !== nothing
                source_rate = HybridPlasmaPIC._open_hall_thermostat_source(
                    thermostat,
                    I,
                    density[I],
                    pressure[I],
                )
                if !iszero(source_rate)
                    combined = HybridPlasmaPIC._from_exact(T, rate + source_rate)
                    isfinite(combined) || throw(
                        HybridPlasmaPIC._OpenHallRetry(
                            :thermostat_rate_range,
                            "mixed Hall thermostat pressure rate exceeds grid range at owned index $I",
                        ),
                    )
                    scale = volume / gamma_minus_one
                    ideal = scale * source_rate
                    thermostat_heat += max(ideal, 0)
                    thermostat_cool += max(-ideal, 0)
                    thermostat_represented += scale * (exact(combined) - exact(represented))
                    represented = combined
                end
            end
            rate_out[I] = represented
            HybridPlasmaPIC._open_hall_add_pressure!(sums, side != 0, row..., represented)
        end
        owned_work, owned_power =
            HybridPlasmaPIC._open_hall_pressure_totals(sums, area, gamma_minus_one, op.sbp.H)
        result = (owned_power, owned_work, faces...)
        if bath_faces !== nothing
            result = (
                result...,
                bath_inward...,
                bath_outward...,
                bath_represented...,
                bath_ideal_entropy,
                bath_represented_entropy,
            )
        end
        if conduction !== nothing
            result = (
                result...,
                net_edge_power,
                ideal_entropy,
                represented_conduction,
                represented_entropy,
            )
        end
        return thermostat === nothing ? result :
               (result..., thermostat_heat, thermostat_cool, thermostat_represented)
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

_mixed_pencil_pressure_affine!(::Nothing, args...) = nothing
function _mixed_pencil_pressure_affine!(
    out::PencilArrays.PencilArray{T},
    input,
    h::T,
    divisor,
    rates,
    weights,
    op,
) where {T}
    HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        _MIXED_PENCIL_ADVANCE,
        "strictly positive RK electron pressure",
    ) do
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
    return out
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
    finite_exchange = any(1:2) do side
        HybridPlasmaPIC._open_hall_finite_bath(faces[side]) &&
            (!iszero(ledger.inward[side]) || !iszero(ledger.outward[side]))
    end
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
            !iszero(ledger.ideal_joint_entropy) || all(iszero, (inward, outward, represented))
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
