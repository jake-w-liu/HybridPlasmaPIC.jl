# Mixed Hall particle storage uses the same rank table and byte transport as
# periodic pencil PIC, with the serial folded-x boundary and SBP cell volumes.
_pencil_particle_comm(op::DistributedMixedShockOperators) = op.comm
_pencil_particle_boundary(::DistributedMixedShockOperators) = Val(:fold_x)

function HybridPlasmaPIC._particle_cell_position(
    ps::HybridPlasmaPIC.ParticleSet{D,T},
    op::DistributedMixedShockOperators{D,T},
    d::Int,
    p::Int,
) where {D,T}
    return HybridPlasmaPIC._mixed_cic_cell_position(ps.x[d][p], op.L[d], op.dx[d], d)
end

@inline function _mixed_pencil_transverse_coordinate(x::T, extent::T) where {T}
    zero(T) <= x < extent && return x
    return HybridPlasmaPIC._periodic_coordinate(x, zero(T), extent, extent)
end

function _pencil_particle_owner(ps, op::DistributedMixedShockOperators{D}, layout, p) where {D}
    stencil = ntuple(Val(D)) do d
        x = ps.x[d][p]
        coordinate = d == 1 ? x : _mixed_pencil_transverse_coordinate(x, op.L[d])
        position = HybridPlasmaPIC._mixed_cic_cell_position(coordinate, op.L[d], op.dx[d], d)
        HybridPlasmaPIC._stencil1d(HybridPlasmaPIC.CIC(), position)
    end
    node = _pencil_stencil_node(stencil, ntuple(_ -> 1, Val(D)), op.n, Val(:fold_x))
    return _pencil_node_owner(layout, node)
end

function _pencil_prepare_migrating_positions!(ps, op::DistributedMixedShockOperators{D}) where {D}
    for d = 2:D, p in eachindex(ps.weight)
        ps.x[d][p] = _mixed_pencil_transverse_coordinate(ps.x[d][p], op.L[d])
    end
    return ps
end

function _mixed_pencil_particle_layout(op::DistributedMixedShockOperators)
    return HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        "Distributed mixed Hall particles",
        "layout",
    ) do
        _pencil_particle_layout(op)
    end
end

function _mixed_pencil_particle_preflight(
    op::DistributedMixedShockOperators{D,T},
    species,
    layout,
    context;
    canonical::Bool,
    fields = (),
    shape = HybridPlasmaPIC.CIC(),
) where {D,T}
    return _agree_configuration(op.comm, context) do
        layout isa _PencilPartitionLayout{D} ||
            throw(ArgumentError("particle layout does not match the mixed Hall dimension"))
        _pencil_particle_layout_storage(layout, op)
        Particle = HybridPlasmaPIC._ElectrostaticHostParticle{D,T}
        species isa AbstractVector && all(ps -> ps isa Particle, species) || throw(
            ArgumentError(
                "mixed Hall pencils require Vector-backed grid-precision particle populations",
            ),
        )
        Base.require_one_based_indexing(species)
        foreach(_pencil_pic_population, species)
        HybridPlasmaPIC._require_independent_hybrid_species(species)
        canonical && _pencil_owned_particles(species, op, layout)
        if !isempty(fields)
            for group in fields
                _require_mixed_components(group, 3, "particle gather field")
            end
            _mixed_pencil_preflight(op, (), Tuple(Iterators.flatten(fields)))
        end
        factors = Tuple((ps.q, ps.m) for ps in species)
        canonical || return factors
        _pencil_require_particle_shape(shape, true)
        return factors, _pencil_shape_tag(shape)
    end
end

function _mixed_pencil_migrate_particles(
    op::DistributedMixedShockOperators{D,T},
    species,
    layout,
) where {D,T}
    context = "Distributed mixed Hall particle migration"
    _mixed_pencil_particle_preflight(op, species, layout, context; canonical = false)
    staged =
        HybridPlasmaPIC._mpi_collective_stage(op.comm, context, "typed population references") do
            HybridPlasmaPIC._ElectrostaticHostParticle{D,T}[ps for ps in species]
        end
    return _pencil_migrate(staged, op, layout, context)
end

function _mixed_pencil_gather_particles(
    op::DistributedMixedShockOperators,
    species,
    layout,
    E,
    B;
    shape = HybridPlasmaPIC.CIC(),
)
    context = "Distributed mixed Hall particle gather"
    fields = (E, B)
    _mixed_pencil_particle_preflight(op, species, layout, context; canonical = true, fields, shape)
    electric, magnetic =
        _pencil_gather_fields(fields, species, op, layout, context, shape, Val(true))
    return (; electric, magnetic)
end

@inline function _mixed_pencil_add_moments!(owned, node, values)
    for c in eachindex(owned)
        owned[c][node...] += values[c]
    end
    return nothing
end

function _mixed_pencil_particle_moments(
    op::DistributedMixedShockOperators{D,T},
    species,
    layout;
    shape = HybridPlasmaPIC.CIC(),
) where {D,T}
    context = "Distributed mixed Hall particle moments"
    _mixed_pencil_particle_preflight(op, species, layout, context; canonical = true, shape)
    Node = NTuple{D,Int}
    Moments = NTuple{4,_PencilCharge}
    exact = HybridPlasmaPIC._exact_rational
    fields, volumes =
        HybridPlasmaPIC._mpi_collective_stage(op.comm, context, "moment storage") do
            # The shared volume helper assumes the canonical half/full SBP norm.
            _mixed_pencil_storage(op)
            ntuple(_ -> HybridPlasmaPIC.distributed_field(op), Val(4)),
            HybridPlasmaPIC._open_hall_cell_volumes(op)
        end
    volume_index(I) = HybridPlasmaPIC._open_hall_end_node(I[1], op.n[1]) ? 1 : 2
    moments = (n = first(fields), momentum = Base.tail(fields))
    _pencil_certified_moments!(
        fields,
        volume_index,
        species,
        op,
        layout,
        (0, 1, 2, 3),
        ntuple(_ -> zero(T), Val(4)),
        volumes,
        shape,
        Val(:fold_x),
        op.comm,
        context,
    ) && return moments
    sums, outgoing =
        HybridPlasmaPIC._mpi_collective_stage(op.comm, context, "moment preparation") do
            Totals = NTuple{4,HybridPlasmaPIC._DyadicSum}
            fresh() = ntuple(_ -> HybridPlasmaPIC._DyadicSum(), Val(4))
            totals = similar(first(op.stage), Totals)
            # Every node needs its own sums, which are updated in place.
            for i in eachindex(parent(totals))
                parent(totals)[i] = fresh()
            end
            owned = PencilArrays.global_view(totals)
            packets = [Dict{Node,Totals}() for _ in layout.by_rank]
            parts, product = HybridPlasmaPIC._dyadic_parts, HybridPlasmaPIC._dyadic_product
            add!(total, term) = HybridPlasmaPIC._dyadic_add!(total, term...)
            for ps in species
                charge = parts(ps.q)
                function amplitudes(p)
                    weight = parts(ps.weight[p])
                    current = ntuple(c -> product(charge, weight, parts(ps.v[c][p])), Val(3))
                    return (product(charge, weight), current...)
                end
                HybridPlasmaPIC._foreach_dyadic_deposit(
                    amplitudes,
                    ps,
                    op,
                    shape,
                    Val(:fold_x),
                ) do node, terms
                    iszero(terms[1][1]) && return nothing
                    owner = _pencil_node_owner(layout, node)
                    row = owner == layout.rank ? owned[node...] : get!(fresh, packets[owner], node)
                    foreach(add!, row, terms)
                    return nothing
                end
            end
            local_sums = ntuple(Val(4)) do c
                field = similar(first(op.stage), _PencilCharge)
                map!(row -> exact(row[c]), parent(field), parent(totals))
                return field
            end
            bytes = map(packets) do packet
                isempty(packet) && return UInt8[]
                rows = [node => map(exact, row) for (node, row) in packet]
                return HybridPlasmaPIC._serialize_mpi_payload(sort!(rows; by = first))
            end
            return local_sums, bytes
        end
    chunks = HybridPlasmaPIC._mpi_alltoallv_bytes(outgoing, op.comm)
    return HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        context,
        "moment assembly and rounding",
    ) do
        owned = map(PencilArrays.global_view, sums)
        for chunk in chunks
            isempty(chunk) && continue
            packet = HybridPlasmaPIC._deserialize_mpi_payload(Vector{Pair{Node,Moments}}, chunk)
            for (node, values) in packet
                _pencil_contains(layout.by_rank[layout.rank], node) ||
                    throw(ArgumentError("mixed Hall moment was delivered to a nonowner"))
                all(isfinite, values) ||
                    throw(ArgumentError("mixed Hall moment packet is not finite"))
                _mixed_pencil_add_moments!(owned, node, values)
            end
        end
        local_fields, local_sums = map(parent, fields), map(parent, sums)
        for I in CartesianIndices(first(local_fields))
            volume = volumes[volume_index(I)]
            for c in eachindex(local_fields)
                value = HybridPlasmaPIC._from_exact(T, local_sums[c][I] / volume)
                isfinite(value) ||
                    throw(ArgumentError("mixed Hall complete particle moment is not finite"))
                local_fields[c][I] = value
            end
        end
        return moments
    end
end
