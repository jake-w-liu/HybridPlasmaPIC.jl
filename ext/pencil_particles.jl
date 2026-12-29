# Physical-pencil particle ownership and tensor-stencil transport. No global field copy.
const _PencilParticle{T} = HybridPlasmaPIC._ElectrostaticHostParticle{3,T}
const _PencilNode = NTuple{3,Int}
const _PencilCharge = Rational{BigInt}
const _PencilPICShape = Union{HybridPlasmaPIC.CIC,HybridPlasmaPIC.TSC,HybridPlasmaPIC.PCS}

_pencil_shape_tag(::HybridPlasmaPIC.CIC) = :cic
_pencil_shape_tag(::HybridPlasmaPIC.TSC) = :tsc
_pencil_shape_tag(::HybridPlasmaPIC.PCS) = :pcs
_pencil_shape_configuration(::HybridPlasmaPIC.CIC) = (;)
_pencil_shape_configuration(::HybridPlasmaPIC.TSC) =
    (shape = :tsc, shape_policy = :canonical_periodic_tensor_tsc_v1)

_pencil_shape_configuration(::HybridPlasmaPIC.PCS) =
    (shape = :pcs, shape_policy = :canonical_periodic_tensor_pcs_v1)

function _pencil_require_particle_shape(shape)
    shape isa _PencilPICShape ||
        throw(ArgumentError("distributed PIC shape must be CIC(), TSC() or PCS()"))
    return nothing
end

function _pencil_pic_population(ps::HybridPlasmaPIC.ParticleSet)
    HybridPlasmaPIC._check_particle_storage_axes(ps)
    HybridPlasmaPIC._require_particle_ordinary_stores(ps, "distributed PIC")
    HybridPlasmaPIC._particle_components_mightalias(ps) &&
        throw(ArgumentError("distributed PIC particle components must be independent"))
    HybridPlasmaPIC._validated_boris_factor(ps)
    HybridPlasmaPIC._validate_particle_positions(ps)
    HybridPlasmaPIC._require_finite_particle_velocities(ps, "distributed PIC")
    all(w -> isfinite(w) && HybridPlasmaPIC._stored_nonnegative(w), ps.weight) ||
        throw(ArgumentError("distributed PIC weights must be finite and nonnegative"))
    return nothing
end

# The caller owns the particles and can change them between two calls. The constructor of a
# model creates all other arrays, so only the particles are checked again.
function _pencil_require_populations(species, ::Type{T}) where {T}
    species isa Vector && all(ps -> ps isa _PencilParticle{T}, species) || throw(
        ArgumentError(
            "distributed PIC requires a Vector of 3D ParticleSets that hold ordinary Vectors",
        ),
    )
    for (s, ps) in enumerate(species)
        _pencil_pic_population(ps)
        any(k -> HybridPlasmaPIC._particle_sets_mightalias(ps, species[k]), 1:(s-1)) &&
            throw(ArgumentError("distributed PIC populations must be independent"))
    end
    return nothing
end

# A bound model advances the particle sets that initialized it, with their charge and mass.
function _pencil_model_species(model, species; bound, factors = bound)
    _pencil_require_populations(species, eltype(model.g.L))
    length(species) == length(model.owners) == length(model._species_scalars) ||
        throw(ArgumentError("distributed PIC species count changed"))
    for (ps, owner, scalars) in zip(species, model.owners, model._species_scalars)
        (!bound || ps === owner) && (!factors || isequal((ps.q, ps.m), scalars)) || throw(
            ArgumentError("distributed PIC owners or factors changed; reinitialize or refresh"),
        )
    end
    return nothing
end

# Restores replace stale component arrays and factors. They still publish into the existing
# ParticleSet objects, so a missing or repeated object would silently discard a species.
function _pencil_restore_owners(model)
    owners = model.owners
    length(owners) == length(model._species_scalars) ||
        throw(ArgumentError("pencil restore requires one particle owner per species"))
    for (s, ps) in enumerate(owners)
        any(k -> ps === owners[k], 1:(s-1)) &&
            throw(ArgumentError("pencil restore requires distinct particle owners"))
    end
    return nothing
end

# Publish restored particles and the clock saved with them.
function _pencil_restore_particles!(model, saved)
    (; particles, clock) = saved
    for (ps, replacement) in zip(model.owners, particles)
        HybridPlasmaPIC._publish_particle_replacement!(ps, replacement)
        ps.q = replacement.q
        ps.m = replacement.m
    end
    model.initialized[] = clock.initialized
    model.primed[] = clock.primed
    model.last_dt[] = clock.last_dt
    model.time[] = clock.time
    model.step[] = clock.step
    return nothing
end

# The clock of an initialized model.
function _pencil_pic_phase_values(primed::Bool, last_dt::T, time::T, step::Int) where {T}
    isfinite(time) && time >= zero(time) && step >= 0 ||
        throw(ArgumentError("distributed PIC clock is invalid"))
    isfinite(last_dt) && (
        primed ? HybridPlasmaPIC._stored_positive(last_dt) :
        HybridPlasmaPIC._particle_stored_zero(last_dt)
    ) || throw(ArgumentError("distributed PIC last_dt must be positive exactly when primed"))
    if step == 0
        HybridPlasmaPIC._particle_stored_zero(time) && !primed || throw(
            ArgumentError(
                "an unstepped distributed PIC model must have zero time and unprimed velocity",
            ),
        )
    else
        time > zero(time) && primed && last_dt <= time || throw(
            ArgumentError(
                "a stepped distributed PIC model must have positive time and primed velocity",
            ),
        )
    end
    HybridPlasmaPIC._require_resolved_dt("distributed PIC history", last_dt)
    return nothing
end

# Standalone electrostatic and single-interval electromagnetic PIC start
# at zero and add to the previous rounded clock. A variable collisional
# wrapper instead rounds its exact elapsed sum and validates that receipt.
function _pencil_pic_rounded_clock(time, step, last_dt)
    HybridPlasmaPIC._resolved_step_clock_interval(time, step, last_dt) ||
        throw(ArgumentError("distributed PIC clock differs from its last interval"))
    return nothing
end

function _pencil_pic_charges(model, species, context)
    comm = model.g.fft.comm
    local_charges =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "physical charge preparation") do
            HybridPlasmaPIC._pic_collection_charges(model.g, zero(model.background_charge), species)
        end
    particle = _pencil_exact_scalar_sum(
        comm,
        context,
        "particle charge serialization",
        "particle charge accumulation",
    ) do
        local_charges.particle
    end
    absolute = _pencil_exact_scalar_sum(
        comm,
        context,
        "absolute charge serialization",
        "absolute charge accumulation",
    ) do
        local_charges.scale
    end
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "physical neutrality") do
        background =
            HybridPlasmaPIC._exact_rational(model.background_charge) *
            prod(HybridPlasmaPIC._exact_rational, model.g.L)
        charges = (
            particle = particle,
            background = background,
            net = particle + background,
            scale = absolute + abs(background),
        )
        HybridPlasmaPIC._espic_check_neutrality(model, charges)
        charges
    end
end

struct _PencilPartitionLayout{D}
    by_rank::Vector{NTuple{D,UnitRange{Int}}}
    rank::Int
    partitions::NTuple{D,Vector{UnitRange{Int}}}
    starts::NTuple{D,Vector{Int}}
    lookup::Array{Int,D}
end

const _PencilParticleLayout = _PencilPartitionLayout{3}

_pencil_particle_comm(g::DistributedFourierGrid) = g.fft.comm
_pencil_particle_boundary(::DistributedFourierGrid) = Val(:periodic)

function _pencil_partition_cover(partitions, starts, n)
    length(partitions) == length(starts) == length(n) ||
        throw(DimensionMismatch("particle rank table dimension differs from the grid"))
    for d in eachindex(n)
        length(starts[d]) == length(partitions[d]) ||
            throw(ArgumentError("particle partition starts have invalid length"))
        previous = 0
        for (i, interval) in enumerate(partitions[d])
            previous < n[d] &&
                first(interval) == previous + 1 &&
                first(interval) <= last(interval) <= n[d] &&
                starts[d][i] == first(interval) ||
                throw(ArgumentError("particle axis partitions do not form an exact ordered cover"))
            previous = last(interval)
        end
        previous == n[d] || throw(ArgumentError("particle axis partitions omit cells"))
    end
    return nothing
end

function _pencil_partition_coordinates(
    partitions,
    starts,
    owned::NTuple{D,UnitRange{Int}},
) where {D}
    return ntuple(Val(D)) do d
        i = searchsortedfirst(starts[d], first(owned[d]))
        i <= length(partitions[d]) && partitions[d][i] == owned[d] ||
            throw(ArgumentError("physical pencil ranges do not form a Cartesian partition product"))
        i
    end
end

function _pencil_particle_layout(g)
    pencil = PencilArrays.pencil(g.physical)
    comm = PencilArrays.get_comm(pencil)
    collective = _pencil_particle_comm(g)
    MPI.Comm_compare(comm, collective) in (MPI.IDENT, MPI.CONGRUENT) ||
        throw(ArgumentError("particle and Fourier communicators must have the same rank ordering"))
    topology = PencilArrays.topology(pencil)
    nranks = MPI.Comm_size(collective)
    D = length(g.n)
    ranges = Vector{NTuple{D,UnitRange{Int}}}(undef, nranks)
    seen = falses(nranks)
    for I in CartesianIndices(size(topology))
        rank = Int(MPI.Cart_rank(comm, [i - 1 for i in Tuple(I)])) + 1
        1 <= rank <= nranks && !seen[rank] ||
            throw(ArgumentError("physical pencil topology does not identify each rank once"))
        remote = PencilArrays.range_remote(pencil, I, PencilArrays.LogicalOrder())
        ranges[rank] = ntuple(d -> Int(first(remote[d])):Int(last(remote[d])), Val(D))
        seen[rank] = true
    end
    all(seen) || throw(ArgumentError("physical pencil topology omits a rank"))
    partitions = ntuple(d -> sort!(unique([owned[d] for owned in ranges]); by = first), Val(D))
    starts = map(axis -> [first(interval) for interval in axis], partitions)
    _pencil_partition_cover(partitions, starts, g.n)
    prod(axis -> BigInt(length(axis)), partitions) == nranks ||
        throw(ArgumentError("physical pencil partition product does not match the communicator"))
    lookup = zeros(Int, map(length, partitions))
    for (rank, owned) in enumerate(ranges)
        coordinates = _pencil_partition_coordinates(partitions, starts, owned)
        iszero(lookup[coordinates...]) ||
            throw(ArgumentError("physical pencil ranks duplicate a partition"))
        lookup[coordinates...] = rank
    end
    all(>(0), lookup) || throw(ArgumentError("physical pencil partition product omits a rank"))
    rank = MPI.Comm_rank(collective) + 1
    ranges[rank] == PencilArrays.range_local(pencil, PencilArrays.LogicalOrder()) ||
        throw(ArgumentError("physical pencil local ranges disagree with its rank table"))
    return _PencilPartitionLayout(ranges, rank, partitions, starts, lookup)
end

@inline _pencil_contains(ranges, idx) = all(d -> idx[d] in ranges[d], eachindex(ranges))

function _pencil_node_owner(layout::_PencilPartitionLayout{D}, idx::NTuple{D,Int}) where {D}
    _pencil_contains(layout.by_rank[layout.rank], idx) && return layout.rank
    all(d -> 1 <= idx[d] <= last(last(layout.partitions[d])), 1:D) ||
        throw(ArgumentError("stencil node is outside the physical pencil ownership table"))
    coordinates = ntuple(d -> searchsortedlast(layout.starts[d], idx[d]), Val(D))
    return layout.lookup[coordinates...]
end

Base.@propagate_inbounds @inline function HybridPlasmaPIC._particle_cell_position(
    ps::HybridPlasmaPIC.ParticleSet{3,T},
    g::DistributedFourierGrid{T},
    d::Int,
    p::Int,
) where {T}
    x = ps.x[d][p]
    isfinite(x) || throw(ArgumentError("particle position x[$d][$p] must be finite"))
    return HybridPlasmaPIC._periodic_cell_position(x, g.L[d], g.dx[d])
end

@inline _pencil_particle_stencil(shape, ps, g, p) = ntuple(
    d ->
        HybridPlasmaPIC._stencil1d(shape, HybridPlasmaPIC._particle_cell_position(ps, g, d, p)),
    length(g.n),
)
@inline _pencil_stencil_node(st, offset, n, ::Val{:periodic}) =
    ntuple(d -> HybridPlasmaPIC._wrapped_cell(st[d][1] + offset[d] - 1, n[d]), length(n))
@inline _pencil_stencil_node(st, offset, n, boundary::Val{:fold_x}) =
    HybridPlasmaPIC._stencil_node_index(st, n, offset, boundary)

# Particles belong to their wrapped lower-cell node for every coupling shape.
# Individual stencil nodes can belong to any rank.
@inline function _pencil_particle_anchor(ps, g, p)
    stencil = _pencil_particle_stencil(HybridPlasmaPIC.CIC(), ps, g, p)
    return _pencil_stencil_node(
        stencil,
        ntuple(_ -> 1, length(g.n)),
        g.n,
        _pencil_particle_boundary(g),
    )
end

@inline _pencil_particle_owner(ps, g, layout, p) =
    _pencil_node_owner(layout, _pencil_particle_anchor(ps, g, p))

_pencil_owned_particles(species, g, layout::_PencilPartitionLayout) =
    _pencil_owned_particles(species, g, layout.by_rank[layout.rank])

function _pencil_owned_particles(species, g, owned::NTuple{D,UnitRange{Int}}) where {D}
    boundary = _pencil_particle_boundary(g)
    for ps in species, p in eachindex(ps.weight)
        all(d -> _pencil_position_in_domain(ps.x[d][p], g.L[d], d, boundary), 1:D) || throw(
            ArgumentError(
                "particle positions must be in the canonical grid domain; refresh the distributed field",
            ),
        )
        _pencil_contains(owned, _pencil_particle_anchor(ps, g, p)) || throw(
            ArgumentError(
                "particle is not on its lower-cell anchor owner; refresh the distributed field",
            ),
        )
    end
    return nothing
end

@inline _pencil_position_in_domain(x, extent, d, ::Val{:periodic}) = zero(x) <= x < extent
@inline _pencil_position_in_domain(x, extent, d, ::Val{:fold_x}) =
    d == 1 ? zero(x) <= x <= extent : zero(x) <= x < extent

_pencil_prepare_migrating_positions!(ps, ::DistributedFourierGrid) = ps

# Every kept subset is detached, even when no particle moves. The retained
# pre-push cache is never published and can safely be reused on the next call.
function _pencil_migrate(species::Vector{P}, g, layout, context) where {P}
    nranks = length(layout.by_rank)
    comm = _pencil_particle_comm(g)
    prepared, outgoing =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "migration preparation") do
            result = P[]
            packets = [Tuple{Int,P}[] for _ = 1:nranks]
            for (s, ps) in enumerate(species)
                indices = [Int[] for _ = 1:nranks]
                for p in eachindex(ps.weight)
                    push!(indices[_pencil_particle_owner(ps, g, layout, p)], p)
                end
                local_population =
                    HybridPlasmaPIC._prepare_particle_replacement(ps, indices[layout.rank])
                push!(result, _pencil_prepare_migrating_positions!(local_population, g))
                for rank = 1:nranks
                    rank == layout.rank && continue
                    isempty(indices[rank]) && continue
                    emigrants = HybridPlasmaPIC._subset_particles(ps, indices[rank])
                    push!(packets[rank], (s, _pencil_prepare_migrating_positions!(emigrants, g)))
                end
            end
            bytes = [
                isempty(packet) ? UInt8[] : HybridPlasmaPIC._serialize_mpi_payload(packet) for
                packet in packets
            ]
            result, bytes
        end
    chunks = HybridPlasmaPIC._mpi_alltoallv_bytes(outgoing, comm)
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "migration assembly") do
        for chunk in chunks
            isempty(chunk) && continue
            incoming = HybridPlasmaPIC._deserialize_mpi_payload(Vector{Tuple{Int,P}}, chunk)
            for (s, ps) in incoming
                1 <= s <= length(prepared) || throw(ArgumentError("invalid incoming species index"))
                destination = prepared[s]
                isequal((ps.q, ps.m), (destination.q, destination.m)) ||
                    throw(ArgumentError("incoming particle charge/mass differ from the species"))
                _pencil_pic_population(ps)
                HybridPlasmaPIC.append_particles!(destination, ps)
            end
        end
        foreach(_pencil_pic_population, prepared)
        _pencil_owned_particles(prepared, g, layout)
        prepared
    end
end

# The type of a model does not name its shape, so all shapes share one compiled model. The next
# two functions select the kernel of the shape at run time. Gather groups of three components:
_pencil_gather(groups, model, species, context) =
    _pencil_gather_fields(groups, species, model.g, model._layout, context, model.shape, Val(false))

# Deposit the charge of all species and add the uniform background.
_pencil_deposit_charge!(rho, model, species, context; trial = false) = _pencil_deposit_moments!(
    (rho,),
    species,
    model.g,
    model._layout,
    (model.background_charge,),
    (0,),
    model.shape,
    context;
    trial,
)

# The lower cell belongs to this pencil after migration. CIC reaches one cell
# above it. TSC and PCS can reach one below and two above. A drift can send
# moments further, so keep room for one more cell on each side in that case.
# On a thin axis assign every global node just one slot, even across the seam.
function _pencil_stencil_window(n::NTuple{D}, box, shape, boundary, drift) where {D}
    below, above = shape isa HybridPlasmaPIC.CIC ? (0, 1) : (1, 2)
    spans = ntuple(Val(D)) do d
        first_cell, last_cell = first(box[d]), last(box[d])
        if d == 1 && boundary isa Val{:fold_x}
            left = min(below + drift, first_cell - 1)
            right = min(above + drift, n[d] - last_cell)
        else
            free = n[d] - length(box[d])
            left = min(below + drift, free)
            right = min(above + drift, free - left)
        end
        start = mod(first_cell - 1 - left, n[d])
        inside = (left+1):(left+length(box[d]))
        return (start, inside, last(inside) + right)
    end
    return (; n, start = map(first, spans), inside = map(s -> s[2], spans), size = map(last, spans))
end

# Both directions take a single wrap. A distant node gets an index larger
# than the stored extent, which the moment pass checks before indexing.
@inline function _pencil_window_index(window, node)
    return map(window.start, window.n, node) do start, n, i
        j = i - start
        ifelse(j > 0, j, j + n)
    end
end
@inline function _pencil_axis_node(start, n, j)
    i = start + j
    return ifelse(i > n, i - n, i)
end

# Gather exactly the occupied stencil coordinates, using maps of the local
# window only. An implicit trial may start one cell below an owned cell.
# The folded mixed Hall path already supplies its whole anchored stencil.
function _pencil_stencil_block(species, g, shape, boundary, box::NTuple{D}; anchored) where {D}
    window = _pencil_stencil_window(g.n, box, shape, boundary, anchored === nothing)
    slots = map(n -> zeros(Int, n), window.size)
    if anchored === nothing
        for ps in species, p in eachindex(ps.weight)
            st = _pencil_particle_stencil(shape, ps, g, p)
            for k = 1:HybridPlasmaPIC.width(shape)
                node = _pencil_stencil_node(st, ntuple(_ -> k, Val(D)), g.n, boundary)
                foreach((axis, j) -> axis[j] = 1, slots, _pencil_window_index(window, node))
            end
        end
    elseif any(ps -> !isempty(ps.weight), species)
        foreach(axis -> fill!(axis, 1), slots)
    end
    coordinates = map(slots, window.start, window.n) do axis, start, n
        indices = findall(!iszero, axis)
        for (i, j) in pairs(indices)
            axis[j] = i
            indices[i] = _pencil_axis_node(start, n, j)
        end
        indices
    end
    return (; window, slots, coordinates, size = map(length, coordinates))
end

@inline _pencil_block_index(block, node) =
    CartesianIndex(map(getindex, block.slots, _pencil_window_index(block.window, node)))

# Keep the field lookup and component loop specialized together. With a
# nested foreach, the CIC gather allocated extra storage for every ion.
function _pencil_gather_population!(
    output,
    blocks,
    block,
    ps,
    g,
    shape,
    stamp,
    ::Type{T},
    boundary,
    complete,
    offset,
) where {T}
    for p in eachindex(ps.weight)
        stencil = _pencil_particle_stencil(shape, ps, g, p)
        for f in eachindex(blocks)
            values = blocks[f]
            vector = HybridPlasmaPIC._gather_vector_stencil(
                stencil,
                g.n,
                stamp,
                T,
                boundary,
                complete,
            ) do node
                return values[_pencil_block_index(block, node)]
            end
            complete isa Val{:implicit} ||
                all(isfinite, vector) ||
                throw(
                    ArgumentError(
                        "distributed PIC gather exceeds the finite stored-field boundary",
                    ),
                )
            for c = 1:3
                output[f][c][offset+p] = vector[c]
            end
        end
    end
    return nothing
end

function _pencil_gather_fields(
    groups::NTuple{F},
    species,
    g,
    layout::_PencilPartitionLayout{D},
    context,
    shape,
    complete;
    anchored = nothing,
    destination = nothing,
) where {F,D}
    # Use the same stencil request round trip for all field groups.
    components = Tuple(Iterators.flatten(groups))
    T = eltype(parent(first(components)))
    Node = NTuple{D,Int}
    Values = NTuple{3F,T}
    stamp = CartesianIndices(ntuple(_ -> HybridPlasmaPIC.width(shape), Val(D)))
    comm, boundary = _pencil_particle_comm(g), _pencil_particle_boundary(g)
    owned = layout.by_rank[layout.rank]
    (block, requests), outgoing =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "stencil request preparation") do
            reach = _pencil_stencil_block(species, g, shape, boundary, owned; anchored)
            nodes = [Node[] for _ in layout.by_rank]
            for J in CartesianIndices(reach.size)
                node = ntuple(d -> reach.coordinates[d][J[d]], Val(D))
                rank = _pencil_node_owner(layout, node)
                rank == layout.rank || push!(nodes[rank], node)
            end
            (reach, nodes),
            [isempty(row) ? UInt8[] : HybridPlasmaPIC._serialize_mpi_payload(row) for row in nodes]
        end
    chunks = HybridPlasmaPIC._mpi_alltoallv_bytes(outgoing, comm)
    replies = HybridPlasmaPIC._mpi_collective_stage(
        comm,
        context,
        "stencil field response preparation",
    ) do
        fields = map(PencilArrays.global_view, components)
        result = [UInt8[] for _ in layout.by_rank]
        for rank in eachindex(chunks)
            isempty(chunks[rank]) && continue
            nodes = HybridPlasmaPIC._deserialize_mpi_payload(Vector{Node}, chunks[rank])
            values = Vector{Values}(undef, length(nodes))
            for (i, node) in pairs(nodes)
                _pencil_contains(owned, node) ||
                    throw(ArgumentError("stencil field request was delivered to a nonowner"))
                values[i] = ntuple(c -> fields[c][node...], Val(3F))
            end
            result[rank] =
                HybridPlasmaPIC._serialize_mpi_payload((nodes = nodes, values = values))
        end
        result
    end
    returned = HybridPlasmaPIC._mpi_alltoallv_bytes(replies, comm)
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "stencil gather") do
        # One dense block of vectors per field group, so that a node costs one lookup.
        blocks = map(_ -> fill(ntuple(_ -> zero(T), Val(3)), block.size), groups)
        views = map(group -> map(PencilArrays.global_view, group), groups)
        for J in CartesianIndices(block.size)
            node = ntuple(d -> block.coordinates[d][J[d]], Val(D))
            _pencil_contains(owned, node) || continue
            foreach(blocks, views) do values, group
                values[J] = map(view -> view[node...], group)
            end
        end
        for rank in eachindex(returned)
            if isempty(requests[rank])
                isempty(returned[rank]) || throw(ArgumentError("unexpected stencil field response"))
                continue
            end
            row = HybridPlasmaPIC._deserialize_mpi_payload(NamedTuple, returned[rank])
            keys(row) == (:nodes, :values) &&
                row.nodes isa Vector{Node} &&
                row.values isa Vector{Values} &&
                isequal(row.nodes, requests[rank]) &&
                length(row.values) == length(row.nodes) ||
                throw(ArgumentError("stencil field response does not match its request"))
            for (node, values) in zip(row.nodes::Vector{Node}, row.values::Vector{Values})
                all(isfinite, values) ||
                    throw(ArgumentError("stencil field response must be finite"))
                J = _pencil_block_index(block, node)
                parts = ntuple(f -> ntuple(c -> values[3(f-1)+c], Val(3)), Val(F))
                foreach((target, part) -> target[J] = part, blocks, parts)
            end
        end
        # On the opening owners, a Newton residual uses one contiguous
        # force vector per component in mobile-species order. A routed
        # gather still needs independent arrays for each population.
        if destination === nothing
            gathers = ntuple(_ -> NTuple{3,Vector{T}}[], Val(F))
        else
            n = sum(ps -> length(ps.weight), species; init = 0)
            destination isa NTuple{F,NTuple{3,Vector{T}}} &&
                all(group -> all(a -> length(a) == n, group), destination) ||
                throw(ArgumentError("implicit force count differs"))
            gathers = destination
        end
        offset = 0
        for ps in species
            output = if destination === nothing
                map(_ -> ntuple(_ -> Vector{T}(undef, length(ps.weight)), Val(3)), groups)
            else
                destination
            end
            _pencil_gather_population!(
                output,
                blocks,
                block,
                ps,
                g,
                shape,
                stamp,
                T,
                boundary,
                complete,
                offset,
            )
            if destination === nothing
                foreach(push!, gathers, output)
            else
                offset += length(ps.weight)
            end
        end
        gathers
    end
end

function _pencil_at_midpoints(f, ps, midpoints, s)
    midpoints === nothing && return f()
    HybridPlasmaPIC._swap_positions_with_midpoints!(ps, midpoints[s])
    try
        return f()
    finally
        HybridPlasmaPIC._swap_positions_with_midpoints!(ps, midpoints[s])
    end
end

# A long chain of double-double additions can lose the rounding certificate
# even if its result is accurate. Split only the crowded nodes into blocks.
# For a tree the count in the error bound can be the maximum number of
# additions along a path. At any one depth the subtrees are disjoint, so
# their absolute term sums add to at most the whole row's. TwoSum retains
# each head error, and each of the two tail additions rounds a residual
# of order (depth + 1) * u times that subtree's absolute sum. Summing over
# levels gives the same quadratic bound as for a single chain. Ordinary
# merges between ranks add the counts, which also bounds the path length.
const _PENCIL_MOMENT_BLOCK = 512
@inline function _pencil_merge_moment_blocks(a, b)
    iszero(a.count) && return b
    iszero(b.count) && return a
    row = HybridPlasmaPIC._moment_row_add(a, b)
    return typeof(row)(row.head, row.tail, row.size, max(a.count, b.count) + 1)
end

# Try to round `background + sum / volume` once for each component and owned node
# from double-double rows. `volumes[volume_index(I)]` is the exact cell volume.
# All ranks agree on whether exact replay is necessary. If a particle is
# out of range, every rank must replay every node, since its owning rank
# may have omitted contributions to other ranks. If only rounding failed,
# each owner can retain all its certified rows.
function _pencil_certified_moments!(
    outputs::NTuple{F,PencilArrays.PencilArray{T}},
    volume_index,
    species,
    g,
    layout::_PencilPartitionLayout{D},
    components::NTuple{F,Int},
    backgrounds,
    volumes,
    shape,
    boundary,
    comm,
    context;
    midpoints = nothing,
    anchored = nothing,
    pending = nothing,
) where {F,T,D}
    Row = HybridPlasmaPIC._MomentRow{F}
    Node = NTuple{D,Int}
    add = HybridPlasmaPIC._moment_row_add
    rows, certified, outgoing =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "certified moment rows") do
            empty = HybridPlasmaPIC._MomentRow(Val(F))
            # Keep local rows and their halo in one allocation. The interior
            # is already the receive buffer, in the physical pencil's order.
            box = layout.by_rank[layout.rank]
            # Hybrid endpoint ions and anchored Hall ions have migrated.
            # Hybrid midpoints, EMPIC charge and current can cross an edge.
            drift = anchored === nothing && (midpoints !== nothing || F < 4)
            reach = _pencil_stencil_window(g.n, box, shape, boundary, drift)
            pencil = PencilArrays.pencil(first(outputs))
            permutation = PencilArrays.permutation(pencil)
            local_rows = fill(empty, permutation * reach.size)
            interior = view(local_rows, (permutation * reach.inside)...)
            totals = PencilArrays.PencilArray(pencil, interior)
            distant = Dict{Node,Row}()
            blocks = Dict{Node,Row}()
            in_range = all(enumerate(species)) do (s, ps)
                _pencil_at_midpoints(ps, midpoints, s) do
                    HybridPlasmaPIC._foreach_certified_deposit(
                        ps,
                        components,
                        g,
                        shape,
                        boundary,
                    ) do node, row
                        all(iszero, row.size) && return nothing
                        J = CartesianIndex(permutation * _pencil_window_index(reach, node))
                        near = checkbounds(Bool, local_rows, J)
                        next = add(near ? local_rows[J] : get(distant, node, empty), row)
                        if next.count == _PENCIL_MOMENT_BLOCK
                            blocks[node] =
                                _pencil_merge_moment_blocks(get(blocks, node, empty), next)
                            next = empty
                        end
                        if near
                            local_rows[J] = next
                        else
                            distant[node] = next
                        end
                        return nothing
                    end
                end
            end
            for (node, row) in blocks
                J = CartesianIndex(permutation * _pencil_window_index(reach, node))
                if checkbounds(Bool, local_rows, J)
                    local_rows[J] = _pencil_merge_moment_blocks(row, local_rows[J])
                else
                    distant[node] = _pencil_merge_moment_blocks(row, distant[node])
                end
            end
            packets = [Pair{Node,Row}[] for _ in layout.by_rank]
            for (node, row) in distant
                push!(packets[_pencil_node_owner(layout, node)], node => row)
            end
            for (J, row) in pairs(IndexCartesian(), local_rows)
                in_range && !iszero(row.count) || continue
                indices = permutation \ Tuple(J)
                _pencil_contains(reach.inside, indices) && continue
                node = map(_pencil_axis_node, reach.start, reach.n, indices)
                push!(packets[_pencil_node_owner(layout, node)], node => row)
            end
            bytes = map(packets) do packet
                in_range && !isempty(packet) || return UInt8[]
                HybridPlasmaPIC._serialize_mpi_payload(packet)
            end
            return totals, in_range, bytes
        end
    chunks = HybridPlasmaPIC._mpi_alltoallv_bytes(outgoing, comm)
    complete = HybridPlasmaPIC._mpi_collective_stage(
        comm,
        context,
        "certified moment assembly and rounding",
    ) do
        certified || return 0
        owned = PencilArrays.global_view(rows)
        for chunk in chunks
            isempty(chunk) && continue
            packet = HybridPlasmaPIC._deserialize_mpi_payload(Vector{Pair{Node,Row}}, chunk)
            for (node, row) in packet
                _pencil_contains(layout.by_rank[layout.rank], node) || throw(
                    ArgumentError("stencil moment contribution was delivered to a nonowner"),
                )
                owned[node...] = add(owned[node...], row)
            end
        end
        doubles = map(HybridPlasmaPIC._certified_volume, volumes)
        all(volume -> !iszero(volume[1]), doubles) || return 0
        status = 2
        storage, offsets, sums = map(parent, outputs), map(Float64, backgrounds), parent(rows)
        for I in CartesianIndices(sums)
            volume = doubles[volume_index(I)]
            for k = 1:F
                value, resolved =
                    HybridPlasmaPIC._certified_moment(T, sums[I], k, volume, offsets[k])
                if !resolved
                    pending === nothing && return 1
                    parent(pending)[I] = true
                    status = 1
                    break
                end
                storage[k][I] = value
            end
        end
        return status
    end
    result = MPI.Allreduce(complete, min, comm)
    result == 0 && pending !== nothing && fill!(parent(pending), true)
    return result == 2
end

# Exact contributions cross ranks before volume division and grid rounding. Component 0 is the
# charge, and components 1 to 3 are the current.
function _pencil_deposit_moments!(
    outputs::NTuple{F},
    species,
    g,
    layout,
    backgrounds::NTuple{F},
    components::NTuple{F,Int},
    shape,
    context;
    midpoints = nothing,
    trial = false,
) where {F}
    Q = HybridPlasmaPIC._exact_rational
    out = first(outputs)
    storage = map(parent, outputs)
    T = eltype(parent(out))
    Row = NTuple{F,Tuple{BigInt,Int}}
    comm = g.fft.comm
    volume, pending =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "stencil moment inputs") do
            all(c -> 0 <= c <= 3, components) ||
                throw(ArgumentError("PIC moment component must be in 0:3"))
            all(a -> eltype(a) === T && axes(a) == axes(first(storage)), storage) ||
                throw(DimensionMismatch("PIC moment outputs must match precision and local axes"))
            midpoints === nothing ||
                length(midpoints) == length(species) ||
                throw(ArgumentError("PIC midpoint rows must match species"))
            mask = similar(out, Bool)
            fill!(parent(mask), false)
            return prod(Q, g.dx), mask
        end
    _pencil_certified_moments!(
        outputs,
        I -> 1,
        species,
        g,
        layout,
        components,
        backgrounds,
        (volume,),
        shape,
        Val(:periodic),
        comm,
        context;
        midpoints,
        pending,
    ) && return nothing
    # A single out-of-range marker triggers replay on every pencil. Leave
    # untouched nodes at a shared read-only zero until a local or remote
    # contribution reaches them.
    fresh() = ntuple(_ -> HybridPlasmaPIC._DyadicSum(), Val(F))
    unused = fresh()
    function local_row!(owned, node)
        row = owned[node...]
        row === unused || return row
        return owned[node...] = fresh()
    end
    sums, outgoing =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "stencil moment preparation") do
            Totals = NTuple{F,HybridPlasmaPIC._DyadicSum}
            totals = similar(out, Totals)
            # Allocate mutable integer accumulators only for unresolved nodes.
            # The mask is local. Form every remote contribution, and let the
            # receiving rank decide which of them it needs.
            mask = parent(pending)
            needed = PencilArrays.global_view(pending)
            wanted(node) = !_pencil_contains(layout.by_rank[layout.rank], node) || needed[node...]
            for i in eachindex(parent(totals))
                mask[i] && (parent(totals)[i] = unused)
            end
            owned = PencilArrays.global_view(totals)
            packets = [Dict{_PencilNode,Totals}() for _ in layout.by_rank]
            parts, mul! = HybridPlasmaPIC._dyadic_parts, HybridPlasmaPIC._mul_int64!
            # The stencil visitor copies each amplitude into its own mutable
            # term. Share q*w across the components and reuse its storage,
            # including the multiplier needed when C long is only 32 bits.
            signed, multiplier = BigInt(), BigInt()
            currents = ntuple(_ -> BigInt(), Val(F))
            for (s, ps) in enumerate(species)
                charge = parts(ps.q)
                numerator = HybridPlasmaPIC._set_int64!(BigInt(), charge[1])
                function amplitudes(p)
                    weight = parts(ps.weight[p])
                    mul!(signed, numerator, weight[1], multiplier)
                    power = charge[2] + weight[2]
                    return map(components, currents) do c, current
                        c == 0 && return signed, power
                        v = parts(ps.v[c][p])
                        return mul!(current, signed, v[1], multiplier), power + v[2]
                    end
                end
                _pencil_at_midpoints(ps, midpoints, s) do
                    HybridPlasmaPIC._foreach_dyadic_deposit(
                        amplitudes,
                        ps,
                        g,
                        shape,
                        Val(:periodic),
                        wanted,
                    ) do node, terms, _
                        all(term -> iszero(term[1]), terms) && return nothing
                        add!(total, term) = HybridPlasmaPIC._dyadic_add!(total, term...)
                        rank = _pencil_node_owner(layout, node)
                        row =
                            rank == layout.rank ? local_row!(owned, node) :
                            get!(fresh, packets[rank], node)
                        foreach(add!, row, terms)
                        return nothing
                    end
                end
            end
            # A sender owns each integer until serialization. Keep the binary
            # scale separate through the last addition on the owning pencil.
            parts_of_row(row) = map(sum -> (sum.integer, sum.power), row)
            bytes = map(packets) do packet
                isempty(packet) && return UInt8[]
                rows = [node => parts_of_row(row) for (node, row) in packet]
                return HybridPlasmaPIC._serialize_mpi_payload(sort!(rows; by = first))
            end
            return totals, bytes
        end
    chunks = HybridPlasmaPIC._mpi_alltoallv_bytes(outgoing, comm)
    return HybridPlasmaPIC._mpi_collective_stage(
        comm,
        context,
        "stencil moment assembly and rounding",
    ) do
        owned = PencilArrays.global_view(sums)
        needed = PencilArrays.global_view(pending)
        for chunk in chunks
            isempty(chunk) && continue
            packet = HybridPlasmaPIC._deserialize_mpi_payload(Vector{Pair{_PencilNode,Row}}, chunk)
            for (node, value) in packet
                _pencil_contains(layout.by_rank[layout.rank], node) ||
                    throw(ArgumentError("stencil moment contribution was delivered to a nonowner"))
                needed[node...] || continue
                # The incoming integers belong to this packet alone. The
                # adder may overwrite them when it aligns the exponents.
                row = local_row!(owned, node)
                for c = 1:F
                    HybridPlasmaPIC._dyadic_add!(row[c], value[c]...)
                end
            end
        end
        offsets = map(Q, backgrounds)
        bases = map(x -> HybridPlasmaPIC._from_exact(T, x), offsets)
        inverse = HybridPlasmaPIC._PreparedFactor(inv(volume))
        nearest, lead = HybridPlasmaPIC._boris_accuracy_mode(), BigInt()
        total = parent(sums)
        for I in eachindex(total)
            parent(pending)[I] || continue
            row = total[I]
            for c in eachindex(storage)
                # Most moments have no background. Reuse the cell-volume
                # factor, with exact rounding if its bound is inconclusive.
                value = if iszero(row[c].integer)
                    bases[c]
                elseif iszero(offsets[c])
                    HybridPlasmaPIC._round_product(
                        T,
                        row[c].integer,
                        inverse,
                        row[c].power,
                        nearest,
                        lead,
                    )
                else
                    HybridPlasmaPIC._from_exact(T, offsets[c] + Q(row[c]) / volume)
                end
                if !isfinite(value)
                    # Only private Newton sources can be rejected and rebuilt.
                    # Their caller agrees on the rejection before any transform.
                    trial && return :overflow
                    throw(ArgumentError("complete distributed stencil moment is not finite"))
                end
                storage[c][I] = value
            end
        end
        return nothing
    end
end
