const _DCPMPI = _CH.MPI
const _DCPMask = CUDA.CuArray{Int32,1,CUDA.DeviceMemory}
const _DCP_LIMIT = min(_CH_INDEX_LIMIT, Int(typemax(Cint)) ÷ _DCP_WORDS)
const _DCP_CONTEXT = "MPI/CUDA slab electrostatic"

include("velocity_bath.jl")
include("pair_supply.jl")
include("photoionization.jl")

struct _DCPSlab
    lower::Int
    upper::Int
    left::Int
    right::Int
end

struct _DCPFields{T}
    rho::_CXVector{T}
    Ex::_CXVector{T}
end

_dcp_fields(T, n) = _DCPFields(_cx_array(T, (n,)), _cx_array(T, (n,)))
_ces_arrays(f::_DCPFields) = (f.rho, f.Ex)

# The winding and work receipts remain binary64 at either particle precision.
struct _DCPArbitraryMotion
    destination::_DCPMask
    winding::NTuple{2,_CHF}
end

struct _DCPMotion{T}
    x::_CXVector{T}
    vx::_CXVector{T}
    masks::NTuple{3,_DCPMask}
    scan::NTuple{3,_DCPMask}
    arbitrary::Union{Nothing,_DCPArbitraryMotion}
end

mutable struct _ResidentCUDAMPIES{C,T} <: _CH.CUDAMPIElectrostaticStepper
    const comm::_DCPMPI.Comm
    const rank::Int
    const size::Int
    slab::_DCPSlab
    layout::Vector{Int}
    owners::_CHStatus
    const configuration::C
    const context::CUDA.CuContext
    const device::CUDA.CuDevice
    const stream::CUDA.CuStream
    const device_uuid::String
    const species::Vector{_CXParticle{1,T}}
    const population_owners::Tuple{Vararg{_CXParticle{1,T}}}
    binding::Vector{
        Tuple{_CXVector{T},_CXVector{T},_CXVector{T},_CXVector{T},_CXVector{T},_CHI,_CHT},
    }
    fields::_DCPFields{T}
    candidate::_DCPFields{T}
    motion::Vector{_DCPMotion{T}}
    recycled::Vector{_CXParticle{1,T}}
    charge_halo::_CXVector{T}
    scratch::_CXVector{T}
    const status::_CHStatus
    initialized::Bool
    time::T
    step::Int
    last_dt::T
    transfer::NTuple{2,Int}
    winding::Union{Nothing,NTuple{2,Float64}}
    bath::Union{Nothing,_CESBathPhase}
    bath_binding::Union{Nothing,_CESBathPhase}
    bath_rows::Union{Nothing,Vector{_DCPBathRows}}
    pair_supply::Union{Nothing,_DCPPairPhase{T}}
    accepted_pair::Union{Nothing,_DCPPairPhase{T}}
    pair_rows::Union{Nothing,Vector{_DCPBathRows}}
    const photo_stock::Union{Nothing,_CESPhotoStock}
    closed::Bool
    const busy::Threads.Atomic{Bool}
end

_dcp_count(slab) = slab.upper - slab.lower + 1

# A layout stores the inclusive upper owned cell of each zero-based rank.
_dcp_uniform_layout(n, ranks) = Int[(r + 1) * n ÷ ranks for r = 0:(ranks-1)]
_dcp_layout_bounds(layout, rank) = (rank == 0 ? 1 : layout[rank] + 1, layout[rank+1])
_dcp_layout_owner(layout, cell) = searchsortedfirst(layout, cell) - 1

function _dcp_slab(layout, rank, ranks)
    lower, upper = _dcp_layout_bounds(layout, rank)
    return _DCPSlab(lower, upper, mod(rank - 1, ranks), mod(rank + 1, ranks))
end

function _dcp_check_layout(layout, n, ranks, width)
    layout isa Vector{Int} && length(layout) == ranks ||
        throw(ArgumentError("MPI/CUDA slab layout needs one Int upper cell per rank"))
    previous = 0
    for upper in layout
        # previous stays in 0:n, so the width subtraction cannot overflow.
        previous < upper <= n ||
            throw(ArgumentError("MPI/CUDA slab layout must increase strictly within the grid"))
        upper - previous >= width ||
            throw(ArgumentError("MPI/CUDA slab layout is too thin for its particle shape"))
        previous = upper
    end
    previous == n || throw(ArgumentError("MPI/CUDA slab layout must end at the last grid cell"))
    return nothing
end

_dcp_stage(f, comm, label) = _CH._mpi_collective_stage(f, comm, _DCP_CONTEXT, label)
_dcp_stage(f, st::_ResidentCUDAMPIES, label) = _dcp_stage(f, st.comm, label)

function _dcp_agree(comm, label, value)
    reference = _DCPMPI.bcast(value, 0, comm)
    return _dcp_stage(comm, label) do
        # Numerically equal values of unlike precision are isequal in Julia.
        # The MPI datatype and packet stride must agree before payload exchange.
        typeof(value) === typeof(reference) && isequal(value, reference) ||
            throw(ArgumentError("$_DCP_CONTEXT ranks disagree on $label"))
        reference
    end
end

function _dcp_gpu(f, st, label)
    return _dcp_stage(st, label) do
        _ch_scope(st.context, st.stream) do
            try
                result = f()
                CUDA.synchronize(st.stream)
                result
            catch
                CUDA.synchronize(st.stream)
                rethrow()
            end
        end
    end
end

function _dcp_operation(f, st, operation)
    st.closed && throw(ArgumentError("MPI/CUDA slab communicator is closed"))
    acquired = false
    try
        _dcp_stage(st, "operation admission") do
            Threads.atomic_cas!(st.busy, false, true) == false ||
                throw(ArgumentError("MPI/CUDA slab already has an active operation"))
            acquired = true
        end
        _dcp_agree(st.comm, "operation", operation)
        return f()
    finally
        acquired && Threads.atomic_xchg!(st.busy, false)
    end
end

function _dcp_devices(comm, rank)
    shared = _DCPMPI.Comm_split_type(comm, _DCPMPI.COMM_TYPE_SHARED, rank)
    try
        local_rank = Int(_DCPMPI.Comm_rank(shared))
        dev, uuid = _dcp_stage(comm, "device discovery") do
            CUDA.functional() ||
                throw(ArgumentError("MPI/CUDA slab requires a functional CUDA device"))
            visible = collect(CUDA.devices())
            index = length(visible) == 1 ? 1 : local_rank + 1
            index <= length(visible) ||
                throw(ArgumentError("rank-local CUDA ordinal exceeds the visible devices"))
            chosen = visible[index]
            chosen, string(CUDA.parent_uuid(chosen))
        end
        bytes = collect(codeunits(uuid))
        all_devices = _DCPMPI.Allgather(bytes, shared)
        _dcp_stage(comm, "distinct physical GPUs") do
            width = length(bytes)
            identities =
                [String(copy(all_devices[i:i+width-1])) for i = 1:width:length(all_devices)]
            allunique(identities) || throw(
                ArgumentError(
                    "MPI/CUDA slab ranks on a shared node require distinct physical GPU UUIDs",
                ),
            )
        end
        return dev, uuid
    finally
        _DCPMPI.free(shared)
    end
end

_dcp_is_arbitrary(config) = config.transport === :cuda_stayers_packed_host_rank_routed_migrants
_dcp_empty_winding(config) = _dcp_is_arbitrary(config) ? (0.0, 0.0) : nothing
_dcp_shape(config) = hasproperty(config, :shape) ? _CH.TSC() : _CH.CIC()
_dcp_charge_halo_width(::_CH.CIC) = 1
_dcp_charge_halo_width(::_CH.TSC) = 3
_dcp_minimum_slab_width(::_CH.CIC) = 1
_dcp_minimum_slab_width(::_CH.TSC) = 2

function _dcp_motion(n, arbitrary, T = Float64)
    masks() = ntuple(_ -> _DCPMask(undef, n), 3)
    routing =
        arbitrary ? _DCPArbitraryMotion(_DCPMask(undef, n), ntuple(_ -> _ch_float(n), 2)) : nothing
    return _DCPMotion(_cx_array(T, (n,)), _cx_array(T, (n,)), masks(), masks(), routing)
end

_dcp_arbitrary_arrays(::Nothing) = ()
_dcp_arbitrary_arrays(w::_DCPArbitraryMotion) = (w.destination, w.winding...)
_dcp_arrays(w::_DCPMotion) =
    (w.x, w.vx, w.masks..., w.scan..., _dcp_arbitrary_arrays(w.arbitrary)...)

function _dcp_particles(n, q::T, m::T) where {T}
    return _CH.ParticleSet{1,T}(
        (_cx_array(T, (n,)),),
        _cx_vectors(T, (n,)),
        _cx_array(T, (n,)),
        _CHI(undef, n),
        _CHT(undef, n),
        q,
        m,
    )
end

function _dcp_recycle(species::Vector{_CXParticle{1,T}}) where {T}
    return _CXParticle{1,T}[
        _CH.ParticleSet{1,T}(ps.x, ps.v, ps.weight, ps.id, ps.tag, ps.q, ps.m) for ps in species
    ]
end

function _dcp_duration(T, dt, fixed = nothing)
    h = _cye_duration(T, dt)
    fixed === nothing ||
        iszero(h) ||
        h == fixed ||
        throw(ArgumentError("MPI/CUDA slab requires its fixed saved dt"))
    return h
end

function _dcp_seed_config(
    n,
    L,
    species,
    dt,
    background,
    ranks,
    migration,
    shape,
    velocity_bath,
    pair_supply = nothing,
    photoionization = nothing,
)
    Sys.WORD_SIZE == 64 || throw(ArgumentError("MPI/CUDA slab requires a 64-bit host"))
    length(n) == length(L) == 1 && n[1] isa Integer && L[1] isa _CXReal || throw(
        ArgumentError("MPI/CUDA slab needs one integer grid count and Float32 or Float64 length"),
    )
    T = typeof(only(L))
    n[1] <= maxintfloat(T) ||
        throw(ArgumentError("MPI/CUDA slab needs exactly represented cell indices"))
    2 <= ranks <= n[1] <= _CH_INDEX_LIMIT || throw(
        ArgumentError("MPI/CUDA slab requires at least two ranks and one or more nodes per rank"),
    )
    shape isa Union{_CH.CIC,_CH.TSC} ||
        throw(ArgumentError("MPI/CUDA slab requires CIC() or TSC() particle shape"))
    n[1] ÷ ranks >= _dcp_minimum_slab_width(shape) ||
        throw(ArgumentError("MPI/CUDA slab TSC requires at least two owned cells on every rank"))
    (migration === :neighbor || migration === :arbitrary) ||
        throw(ArgumentError("MPI/CUDA slab migration must be :neighbor or :arbitrary"))
    grid = _CH.YeeGrid((Int(only(n)),), L; boundaries = (:periodic,))
    dx = only(grid.dx)
    _cye_positive("MPI/CUDA slab half-cell width", dx / 2)
    h = _cye_positive("MPI/CUDA slab dt", _dcp_duration(T, dt))
    fixed = _cex_scalar(T, background, "MPI/CUDA slab background")
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("MPI/CUDA slab requires nearest host rounding and gradual underflow"))
    species isa AbstractVector &&
        !isempty(species) &&
        axes(species, 1) == Base.OneTo(length(species)) ||
        throw(ArgumentError("MPI/CUDA slab requires ordered host particle seeds"))
    _CH._check_mpi_count(length(species), "MPI/CUDA slab population count")
    scalars = Tuple{T,T}[]
    kicks = T[]
    for ps in species
        ps isa _CH.ParticleSet{1,T} ||
            throw(ArgumentError("MPI/CUDA slab requires D1 $T particle seeds matching the grid"))
        all(a -> a isa Vector, (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)) ||
            throw(ArgumentError("MPI/CUDA slab construction seeds must use ordinary host vectors"))
        _CH._check_particle_storage_axes(ps)
        length(ps.weight) <= _DCP_LIMIT ||
            throw(ArgumentError("MPI/CUDA slab particle count exceeds its fixed packet domain"))
        push!(scalars, (ps.q, ps.m))
        push!(kicks, _cex_kick(ps, h))
    end
    _CH._require_independent_hybrid_species(species)
    config = (
        n = grid.n,
        L = grid.L,
        dx = grid.dx,
        dt = h,
        background_charge = fixed,
        ranks = ranks,
        species = Tuple(scalars),
        half_kick = Tuple(kicks),
        topology = :rank_ordered_periodic_node_edge_slab,
        stage = :integer_velocity_verlet,
        poisson = :exclusive_rank_prefix_closed_zero_mean,
        transport = :cuda_stayers_packed_host_neighbor_migrants,
    )
    if shape isa _CH.TSC
        config = merge(config, (shape = :nodal_tsc_face_linear,))
    end
    bath = _dcp_bath_configuration(velocity_bath, h, species)
    if bath !== nothing
        config = merge(config, (velocity_bath = bath,))
    end
    count(!isnothing, (velocity_bath, pair_supply, photoionization)) <= 1 ||
        throw(ArgumentError("MPI/CUDA supports one completed-interval source policy"))
    supply = _dcp_pair_configuration(pair_supply, species)
    supply === nothing || (config = merge(config, (pair_supply = supply,)))
    photo = _dcp_photo_configuration(photoionization, species)
    photo === nothing || (config = merge(config, (photoionization = photo,)))
    migration === :neighbor && return config
    return merge(
        config,
        (
            transport = :cuda_stayers_packed_host_rank_routed_migrants,
            winding_policy = :exact_dyadic_residue_represented_trajectory_mean,
            winding_limit = _DCP_WIND_LIMIT,
        ),
    )
end

"""
    cuda_mpi_electrostatic_stepper(n, L, species; dt, comm=MPI.COMM_WORLD,
                                  background_charge=0, migration=:neighbor,
                                  shape=CIC(), velocity_bath=nothing, pair_supply=nothing,
                                  photoionization=nothing)

Collectively construct a rank-owned periodic D1/3V electrostatic solver.
The grid length and all particles share one precision, Float32 or Float64.
Give one already-owned ordinary host seed collection per rank.
Each participating rank selects a unique physical CUDA device on its node.
`shape=TSC()` selects quadratic nodal charge and matched linear face gathers,
with at least two cells on every rank.
`migration=:arbitrary` enables bounded periodic winding and direct rank routing.
`velocity_bath=(frequency, temperature, seed)` applies a resident OU kick
after each closing field kick and requires globally unique positive particle IDs.
`pair_supply=(rate=..., capacity=..., weight=...)` configures finite, resident growth of
matched opposite-charge pairs at accepted Verlet boundaries.
`photoionization=(hazard=..., capacity=..., weight=..., photon_energy=..., binding_energy=...)`
selects a distributed stationary neutral reservoir with a constant per-neutral hazard.
See `docs/CUDA_MPI_ELECTROSTATIC.md`.
"""
function _CH.cuda_mpi_electrostatic_stepper(
    n::Tuple,
    L::Tuple,
    species::AbstractVector;
    dt::Real,
    comm::_DCPMPI.Comm = _DCPMPI.COMM_WORLD,
    background_charge::Real = 0,
    migration = :neighbor,
    shape = _CH.CIC(),
    velocity_bath = nothing,
    pair_supply = nothing,
    photoionization = nothing,
)
    _CH.ensure_mpi_initialized!()
    private_comm = _DCPMPI.Comm_dup(comm)
    try
        rank, size = Int(_DCPMPI.Comm_rank(private_comm)), Int(_DCPMPI.Comm_size(private_comm))
        cfg = _dcp_stage(private_comm, "initial configuration") do
            _dcp_seed_config(
                n,
                L,
                species,
                dt,
                background_charge,
                size,
                migration,
                shape,
                velocity_bath,
                pair_supply,
                photoionization,
            )
        end
        _dcp_agree(private_comm, "configuration", cfg)
        T = typeof(cfg.dt)
        bath = _ces_bath(cfg)
        seed_ids = if bath === nothing
            nothing
        else
            ids = _dcp_stage(private_comm, "velocity bath seed ID preparation") do
                [copy(ps.id) for ps in species]
            end
            _dcp_bath_require_ids(private_comm, ids)
            ids
        end
        supply = _dcp_pair_seed(private_comm, _ces_growth_config(cfg), species)
        dev, uuid = _dcp_devices(private_comm, rank)
        return _dcp_stage(private_comm, "initial resident allocation") do
            CUDA.device!(dev) do
                context, stream = CUDA.context(), CUDA.CuStream()
                _ch_scope(context, stream) do
                    layout = _dcp_uniform_layout(only(cfg.n), size)
                    slab = _dcp_slab(layout, rank, size)
                    count = _dcp_count(slab)
                    owners = _cye_restore_particles(
                        T,
                        [
                            (
                                x = ps.x,
                                v = ps.v,
                                weight = ps.weight,
                                id = seed_ids === nothing ? ps.id : seed_ids[s],
                                tag = ps.tag,
                                q = ps.q,
                                m = ps.m,
                            ) for (s, ps) in enumerate(species)
                        ],
                    )
                    motion =
                        [_dcp_motion(length(ps.weight), _dcp_is_arbitrary(cfg), T) for ps in owners]
                    recycled = [_dcp_particles(length(ps.weight), ps.q, ps.m) for ps in owners]
                    fields = _dcp_fields(T, count)
                    foreach(a -> fill!(a, zero(T)), _ces_arrays(fields))
                    status = _CHStatus(undef, 3)
                    stock_owner = (; rank, size, stream, status)
                    photo_stock = _dcp_photo_stock(stock_owner, _ces_photo_config(cfg))
                    initial_bath = bath === nothing ? nothing : _ces_zero_bath(zero(UInt64))
                    st = _ResidentCUDAMPIES(
                        private_comm,
                        rank,
                        size,
                        slab,
                        layout,
                        _ch_device_vector(layout),
                        cfg,
                        context,
                        dev,
                        stream,
                        uuid,
                        owners,
                        Tuple(owners),
                        [_cx_binding(ps) for ps in owners],
                        fields,
                        _dcp_fields(T, count),
                        motion,
                        recycled,
                        _cx_array(T, (count + _dcp_charge_halo_width(_dcp_shape(cfg)),)),
                        _cx_array(T, (count,)),
                        status,
                        false,
                        zero(T),
                        0,
                        zero(T),
                        (0, 0),
                        _dcp_empty_winding(cfg),
                        initial_bath,
                        initial_bath,
                        bath === nothing ? nothing : _dcp_bath_bind(owners, nothing, bath),
                        supply,
                        supply,
                        supply === nothing ? nothing : _dcp_bath_bind(owners, nothing, nothing),
                        photo_stock,
                        false,
                        Threads.Atomic{Bool}(false),
                    )
                    _dcp_storage(st)
                    _dcp_validate_particles(st, owners)
                    CUDA.synchronize(stream)
                    st
                end
            end
        end
    catch
        _DCPMPI.free(private_comm)
        rethrow()
    end
end

function _dcp_leaf(a::_DCPMask, n, st)
    length(a) == n && CUDA.context(a) == st.context && CUDA.device(a) == st.device ||
        throw(ArgumentError("MPI/CUDA slab scan binding differs"))
    a.data[]
    return nothing
end

_dcp_leaf(a, n, st) = _cye_leaf(a, n, st.context, st.device)

function _dcp_storage(st)
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("MPI/CUDA slab requires nearest host rounding and gradual underflow"))
    # Commit replaces leaves on the original ParticleSet objects. A clone
    # sharing all seven leaves would otherwise detach that object at commit.
    length(st.species) == length(st.population_owners) &&
        all(i -> st.species[i] === st.population_owners[i], eachindex(st.species)) ||
        throw(ArgumentError("MPI/CUDA slab population owner changed"))
    all(length(a) == length(st.species) for a in (st.binding, st.motion, st.recycled)) ||
        throw(ArgumentError("MPI/CUDA slab particle workspace inventory changed"))
    n = _dcp_count(st.slab)
    arrays = Any[_ces_arrays(st.fields)..., _ces_arrays(st.candidate)..., st.scratch]
    foreach(a -> _dcp_leaf(a, n, st), arrays)
    _dcp_leaf(st.charge_halo, n + _dcp_charge_halo_width(_dcp_shape(st.configuration)), st)
    _dcp_leaf(st.status, 3, st)
    cfg = st.configuration
    _dcp_check_layout(st.layout, only(cfg.n), st.size, _dcp_minimum_slab_width(_dcp_shape(cfg)))
    st.slab == _dcp_slab(st.layout, st.rank, st.size) ||
        throw(ArgumentError("MPI/CUDA slab owned bounds differ from its layout"))
    _dcp_leaf(st.owners, st.size, st)
    Array(st.owners) == st.layout ||
        throw(ArgumentError("MPI/CUDA slab device owner table differs from its layout"))
    append!(arrays, (st.charge_halo, st.status, st.owners))
    bath_rows = st.bath_rows
    bath = _ces_bath(cfg)
    (bath === nothing) == (st.bath === nothing) == (bath_rows === nothing) &&
        (bath_rows === nothing || length(bath_rows) == length(st.species)) ||
        throw(ArgumentError("MPI/CUDA velocity bath workspace inventory changed"))
    pair_rows = st.pair_rows
    supply = _ces_growth_config(cfg)
    (supply === nothing) == (st.pair_supply === nothing) == (pair_rows === nothing) &&
        (pair_rows === nothing || length(pair_rows) == length(st.species) == 2) ||
        throw(ArgumentError("MPI/CUDA pair supply identity workspace differs"))
    photo, stock = _ces_photo_config(cfg), st.photo_stock
    (photo === nothing) == (stock === nothing) ||
        throw(ArgumentError("MPI/CUDA neutral optical workspace differs"))
    if stock !== nothing
        _ch_vector_binding(
            stock.lifetimes,
            _dcp_photo_local_count(photo.capacity, st.rank, st.size),
            st.context,
            st.device,
        )
        _dcp_leaf(stock.counts, 2, st)
        append!(arrays, (stock.lifetimes, stock.counts))
    end
    for (i, ps) in enumerate(st.species)
        leaves = _cx_binding(ps)
        q, m = st.configuration.species[i]
        isequal((ps.q, ps.m), (q, m)) &&
            all(j -> leaves[j] === st.binding[i][j], eachindex(leaves)) ||
            throw(ArgumentError("MPI/CUDA slab original particle binding changed"))
        np = length(ps.weight)
        0 <= np <= _DCP_LIMIT ||
            throw(ArgumentError("MPI/CUDA slab particle count exceeds capacity"))
        foreach(a -> _dcp_leaf(a, np, st), leaves)
        (_dcp_is_arbitrary(st.configuration) == (st.motion[i].arbitrary !== nothing)) ||
            throw(ArgumentError("MPI/CUDA slab migration workspace policy differs"))
        foreach(a -> _dcp_leaf(a, np, st), _dcp_arrays(st.motion[i]))
        old = st.recycled[i]
        foreach(a -> _dcp_leaf(a, length(old.weight), st), _cx_binding(old))
        append!(arrays, (leaves..., _dcp_arrays(st.motion[i])..., _cx_binding(old)...))
        if bath_rows !== nothing
            rows = bath_rows[i]
            _ces_bath_active(bath, i) == (rows.transfer !== nothing) ||
                throw(ArgumentError("MPI/CUDA velocity bath species workspace differs"))
            work = _dcp_bath_arrays(rows)
            foreach(a -> _dcp_leaf(a, np, st), work)
            append!(arrays, work)
        end
        if pair_rows !== nothing
            rows = pair_rows[i]
            rows.transfer === nothing ||
                throw(ArgumentError("MPI/CUDA pair supply has an incompatible identity workspace"))
            work = _dcp_bath_arrays(rows)
            foreach(a -> _dcp_leaf(a, np, st), work)
            append!(arrays, work)
        end
    end
    _ch_independent(arrays)
    pair_rows === nothing || _dcp_pair_seal(st, pair_rows, st.species, st.pair_supply)
    if bath_rows !== nothing
        for (ps, rows) in zip(st.species, bath_rows)
            _ch_launch!(
                st,
                "accepted velocity bath particle identity",
                _dcp_bath_id_values!,
                length(ps.id),
                ps.id,
                rows.accepted_id,
            )
        end
    end
    return nothing
end

function _dcp_validate_particles(st, species, slab = st.slab; marker_counts = nothing)
    cfg = st.configuration
    for ps in species
        _ch_launch!(
            st,
            "slab particle values",
            _ch_particle_values!,
            length(ps.weight),
            only(ps.x),
            ps.v,
            ps.weight,
            only(cfg.L),
        )
        _ch_launch!(
            st,
            "slab particle ownership",
            _dcp_owned!,
            length(ps.weight),
            only(ps.x),
            only(cfg.L),
            only(cfg.dx),
            only(cfg.n),
            slab.lower,
            slab.upper,
            _dcp_shape(cfg),
            marker_counts,
        )
    end
    return nothing
end

# The accepted ID arrays only witness local rows. Before the first
# batch an increased global maximum still classifies every row as an
# original. Collective agreement cannot detect the same edit on all ranks.
function _dcp_check_source(st)
    # An agreed edit to the bath epoch changes the next draw. A consistent
    # edit to the work total would enter the opening ledger of the next step.
    st.bath === nothing || _ces_bound_bath(st)
    isequal(st.pair_supply, st.accepted_pair) ||
        throw(ArgumentError("MPI/CUDA slab differs from its accepted source phase"))
    return nothing
end

function _dcp_ready(st; marker_counts = nothing)
    _dcp_check_source(st)
    _dcp_storage(st)
    _cye_phase(st.initialized, st.time, st.step, st.last_dt, st.configuration.dt)
    _ces_bath_phase(st, st.bath, st.step)
    _dcp_pair_phase(
        _ces_growth_config(st.configuration),
        st.pair_supply,
        st.time,
        st.step,
        st.configuration.dt,
    )
    marker_counts === nothing || _dcp_leaf(marker_counts, _dcp_count(st.slab), st)
    _dcp_validate_particles(st, st.species; marker_counts)
    st.photo_stock === nothing || return _dcp_photo_native_stock(st, st.fields)
    _ch_launch!(st, "slab fields", _ch_vector_values!, _dcp_count(st.slab), _ces_arrays(st.fields))
    return nothing
end

function _dcp_host_values(a, i, count, st)
    CUDA.synchronize(st.stream)
    host = Vector{eltype(a)}(undef, count)
    copyto!(host, 1, a, i, count)
    return host
end

_dcp_scalar(a, i, st) = only(_dcp_host_values(a, i, 1, st))

function _dcp_native(x, name)
    _ch_supported(x) ||
        throw(ArgumentError("MPI/CUDA slab $name exceeds native $(typeof(x)) range"))
    return x
end

function _dcp_owned_mean(st, a)
    _ch_launch!(
        st,
        "slab mean operands",
        _dcp_scaled_sum_input!,
        length(a),
        st.scratch,
        a,
        only(st.configuration.n),
    )
    return _dcp_native(sum(st.scratch), "local mean")
end

function _dcp_sendrecv!(st, send::Vector{T}, recv::Vector{T}, destination, source, tag) where {T}
    _, status = _DCPMPI.Sendrecv!(
        send,
        recv,
        st.comm,
        _DCPMPI.Status;
        dest = destination,
        source,
        sendtag = tag,
        recvtag = tag,
    )
    _dcp_stage(st, "host neighbor message length") do
        _DCPMPI.Get_count(status, T) == length(recv) ||
            throw(ArgumentError("MPI/CUDA slab neighbor message length disagrees with its record"))
    end
    return recv
end

_dcp_outgoing_charge(st, ::_CH.CIC, n) = _dcp_scalar(st.charge_halo, n + 1, st)

function _dcp_outgoing_charge(st, ::_CH.TSC, n)
    left = _dcp_scalar(st.charge_halo, 1, st)
    right = _dcp_host_values(st.charge_halo, n + 2, 2, st)
    return left, right
end

function _dcp_exchange_charge(st, ::_CH.CIC, outgoing)
    slab = st.slab
    received = [zero(outgoing)]
    _dcp_sendrecv!(st, [outgoing], received, slab.right, slab.left, 11)
    return only(received)
end

function _dcp_exchange_charge(st, ::_CH.TSC, outgoing)
    slab = st.slab
    left, right = outgoing
    from_left, from_right = similar(right), [zero(left)]
    _dcp_sendrecv!(st, right, from_left, slab.right, slab.left, 11)
    _dcp_sendrecv!(st, [left], from_right, slab.left, slab.right, 12)
    return (from_left[1], from_left[2]), only(from_right)
end

function _dcp_merge_charge!(st, out, ::_CH.CIC, incoming)
    _dcp_native(incoming, "charge halo")
    _ch_launch!(
        st,
        "slab charge halo merge",
        _dcp_close_charge!,
        length(out),
        out,
        st.charge_halo,
        incoming,
        st.configuration.background_charge,
    )
    return nothing
end

function _dcp_merge_charge!(st, out, ::_CH.TSC, incoming)
    first_two, last = incoming
    foreach(x -> _dcp_native(x, "charge halo"), (first_two..., last))
    _ch_launch!(
        st,
        "slab TSC charge halo merge",
        _dcp_close_tsc_charge!,
        length(out),
        out,
        st.charge_halo,
        first_two,
        last,
        st.configuration.background_charge,
    )
    return nothing
end

_dcp_exchange_faces(st, field, ::_CH.CIC) = (zero(eltype(field)), zero(eltype(field)))

function _dcp_exchange_faces(st, field, ::_CH.TSC)
    slab = st.slab
    first, last = _dcp_gpu(st, "TSC boundary electric faces") do
        _dcp_scalar(field, 1, st), _dcp_scalar(field, length(field), st)
    end
    left, right = [zero(first)], [zero(last)]
    _dcp_sendrecv!(st, [last], left, slab.right, slab.left, 13)
    _dcp_sendrecv!(st, [first], right, slab.left, slab.right, 14)
    return _dcp_stage(st, "TSC electric face halo") do
        return (
            _dcp_native(only(left), "left electric face"),
            _dcp_native(only(right), "right electric face"),
        )
    end
end

function _dcp_solve!(st, dest, species, workspace = st.motion)
    cfg = st.configuration
    n, L, dx, slab = only(cfg.n), only(cfg.L), only(cfg.dx), st.slab
    local_n = _dcp_count(slab)
    shape = _dcp_shape(cfg)
    outgoing = _dcp_gpu(st, "rank-local charge deposition") do
        fill!(st.charge_halo, zero(dx))
        source = st.pair_supply
        paired = source !== nothing && source.born > 0
        keys = if paired
            ntuple(s -> _dcp_pair_local_keys(st, species[s], workspace[s], source, s), 2)
        else
            nothing
        end
        for (s, ps) in enumerate(species)
            _ch_zero(ps.q) && continue
            if keys === nothing
                _ch_launch!(
                    st,
                    "slab charge",
                    _dcp_charge!,
                    length(ps.weight),
                    st.charge_halo,
                    only(ps.x),
                    ps.weight,
                    ps.q,
                    L,
                    dx,
                    n,
                    slab.lower,
                    slab.upper,
                    shape,
                )
            else
                other = 3 - s
                _ch_launch!(
                    st,
                    "slab matched source charge",
                    _dcp_pair_charge!,
                    length(ps.weight),
                    st.charge_halo,
                    only(ps.x),
                    ps.weight,
                    ps.id,
                    only(species[other].x),
                    keys[other],
                    source.initial_max_id,
                    _dcp_pair_slot_limit(cfg, source),
                    s,
                    ps.q,
                    L,
                    dx,
                    n,
                    slab.lower,
                    slab.upper,
                    shape,
                )
            end
        end
        _ch_launch!(
            st,
            "slab charge/halo",
            _ch_vector_values!,
            length(st.charge_halo),
            (st.charge_halo,),
        )
        _dcp_outgoing_charge(st, shape, local_n)
    end
    received = _dcp_exchange_charge(st, shape, outgoing)
    local_mean = _dcp_gpu(st, "charge halo and local mean") do
        _dcp_merge_charge!(st, dest.rho, shape, received)
        _dcp_owned_mean(st, dest.rho)
    end
    mean = _DCPMPI.Allreduce(local_mean, +, st.comm)
    tail = _dcp_gpu(st, "resident local Gauss scan") do
        _dcp_native(mean, "projected charge mean")
        _ch_launch!(
            st,
            "slab Gauss increments",
            _dcp_gauss_increment!,
            local_n,
            st.scratch,
            dest.rho,
            mean,
            dx,
        )
        accumulate!(+, dest.Ex, st.scratch)
        _ch_launch!(st, "checked slab Gauss scan", _ch_vector_values!, local_n, (dest.Ex,))
        _dcp_scalar(dest.Ex, local_n, st)
    end
    prefix = [zero(tail)]
    _DCPMPI.Exscan!([tail], prefix, +, st.comm)
    offset = st.rank == 0 ? zero(tail) : only(prefix)
    global_tail = _DCPMPI.Allreduce(tail, +, st.comm)
    local_E_mean = _dcp_gpu(st, "rank prefix and periodic closure") do
        _dcp_native(offset, "rank-exclusive Gauss prefix")
        _dcp_native(global_tail, "global Gauss tail")
        _ch_launch!(
            st,
            "slab periodic prefix closure",
            _dcp_close_prefix!,
            local_n,
            dest.Ex,
            slab.lower,
            n,
            offset,
            global_tail,
        )
        _dcp_owned_mean(st, dest.Ex)
    end
    E_mean = _DCPMPI.Allreduce(local_E_mean, +, st.comm)
    _dcp_gpu(st, "zero-mean electric gauge") do
        _dcp_native(E_mean, "electric mean")
        _ch_launch!(st, "slab electric gauge", _dcp_field_mean!, local_n, dest.Ex, E_mean)
    end
    return nothing
end

function _dcp_prepare_migration!(st, h, shape, halo)
    cfg, slab = st.configuration, st.slab
    L, dx, n = only(cfg.L), only(cfg.dx), only(cfg.n)
    return _dcp_gpu(st, "first kicks, drift and departure packing") do
        map(eachindex(st.species)) do s
            ps, w = st.species[s], st.motion[s]
            np = length(ps.weight)
            if np == 0
                return (kept = 0, left = UInt64[], right = UInt64[])
            end
            _ch_launch!(
                st,
                "slab half-kick and drift",
                _dcp_drift!,
                np,
                w.x,
                w.vx,
                w.masks,
                only(ps.x),
                ps.v[1],
                st.fields.Ex,
                cfg.half_kick[s],
                h,
                L,
                dx,
                n,
                slab.lower,
                slab.upper,
                shape,
                halo,
            )
            for c = 1:3
                accumulate!(+, w.scan[c], w.masks[c])
            end
            kept, left, right = ntuple(c -> Int(_dcp_scalar(w.scan[c], np, st)), 3)
            all(x -> 0 <= x <= np, (kept, left, right)) && kept + left + right == np ||
                throw(ArgumentError("MPI/CUDA slab migration partition lost a particle"))
            if iszero(left) && iszero(right)
                return (kept = kept, left = UInt64[], right = UInt64[])
            end
            words = _dcp_words(typeof(h))
            packets = (_CHI(undef, words * left), _CHI(undef, words * right))
            _ch_launch!(
                st,
                "slab departure packing",
                _dcp_pack!,
                np,
                packets,
                w.masks,
                w.scan,
                w.x,
                w.vx,
                ps.v[2],
                ps.v[3],
                ps.weight,
                ps.id,
                ps.tag,
            )
            return (kept = kept, left = Array(packets[1]), right = Array(packets[2]))
        end
    end
end

function _dcp_exchange(st, send, destination, source, tag)
    length_in = Int64[0]
    _dcp_sendrecv!(st, Int64[length(send)], length_in, destination, source, tag)
    received = _dcp_stage(st, "arrival packet allocation") do
        nwords = only(length_in)
        words = _dcp_words(typeof(st.configuration.dt))
        0 <= nwords <= words * _DCP_LIMIT && rem(nwords, words) == 0 ||
            throw(ArgumentError("MPI/CUDA slab arrival packet size is outside capacity"))
        Vector{UInt64}(undef, nwords)
    end
    _dcp_sendrecv!(st, send, received, destination, source, tag + 1)
    return received
end

function _dcp_arrivals(st, packed)
    slab = st.slab
    return map(packed) do p
        right = _dcp_exchange(st, p.left, slab.left, slab.right, 21)
        left = _dcp_exchange(st, p.right, slab.right, slab.left, 23)
        (left = left, right = right)
    end
end

_dcp_arrival_batches(incoming::NamedTuple) = (incoming.left, incoming.right)
_dcp_arrival_batches(incoming::Vector{UInt64}) = (incoming,)
function _dcp_sent_count(p, words)
    return haskey(p, :sent) ? p.sent : (length(p.left) + length(p.right)) ÷ words
end

function _dcp_settle!(st, packed, received)
    return _dcp_gpu(st, "resident stayer compaction and arrival upload") do
        T = typeof(st.configuration.dt)
        words = _dcp_words(T)
        candidates = _CXParticle{1,T}[]
        workspace = _DCPMotion{T}[]
        balance = Vector{Int64}(undef, length(st.species))
        sent, received_count = 0, 0
        for (s, ps) in enumerate(st.species)
            p, incoming, w = packed[s], received[s], st.motion[s]
            batches = _dcp_arrival_batches(incoming)
            arrivals = sum(length, batches) ÷ words
            total = p.kept + arrivals
            total <= _DCP_LIMIT ||
                throw(ArgumentError("MPI/CUDA slab arrival would exceed local particle capacity"))
            original = length(ps.weight)
            recycling = st.recycled[s]
            dest = length(recycling.weight) == total ? recycling : _dcp_particles(total, ps.q, ps.m)
            leaves = _cx_binding(dest)
            if p.kept > 0
                _ch_launch!(
                    st,
                    "slab local compaction",
                    _dcp_keep!,
                    original,
                    leaves,
                    w.masks,
                    w.scan,
                    w.x,
                    w.vx,
                    ps.v[2],
                    ps.v[3],
                    ps.weight,
                    ps.id,
                    ps.tag,
                )
            end
            start = p.kept
            for batch in batches
                count = length(batch) ÷ words
                if count > 0
                    _ch_launch!(
                        st,
                        "slab arrivals",
                        _dcp_unpack!,
                        count,
                        leaves,
                        _ch_device_vector(batch),
                        start,
                    )
                    start += count
                end
            end
            push!(candidates, dest)
            push!(
                workspace,
                total == original ? w : _dcp_motion(total, _dcp_is_arbitrary(st.configuration), T),
            )
            departures = _dcp_sent_count(p, words)
            sent = Base.checked_add(sent, departures)
            received_count = Base.checked_add(received_count, arrivals)
            balance[s] = departures - arrivals
        end
        _dcp_validate_particles(st, candidates)
        (
            particles = candidates,
            workspace = workspace,
            transfer = (sent, received_count),
            balance = balance,
        )
    end
end

function _dcp_geometry(st)
    return (
        slab = st.slab,
        layout = st.layout,
        owners = st.owners,
        charge_halo = st.charge_halo,
        scratch = st.scratch,
    )
end

function _dcp_commit!(
    st,
    part,
    fields,
    candidate,
    geometry,
    binding,
    recycled,
    motion,
    time,
    step,
    last_dt,
    transfer,
    winding,
    bath,
    bath_rows,
    pair_supply,
    pair_rows,
)
    # No MPI/device calls, conversions or allocations follow this first store.
    for s in eachindex(st.species)
        old, new = st.species[s], part[s]
        old.x, old.v, old.weight, old.id, old.tag = new.x, new.v, new.weight, new.id, new.tag
    end
    st.fields, st.candidate = fields, candidate
    st.slab, st.layout, st.owners = geometry.slab, geometry.layout, geometry.owners
    st.charge_halo, st.scratch = geometry.charge_halo, geometry.scratch
    st.binding, st.recycled, st.motion = binding, recycled, motion
    st.time, st.step, st.last_dt = time, step, last_dt
    st.transfer = transfer
    st.winding = winding
    st.bath, st.bath_rows = bath, bath_rows
    st.bath_binding = bath
    st.pair_supply, st.pair_rows = pair_supply, pair_rows
    st.accepted_pair = pair_supply
    st.initialized = true
    return st
end

function _CH.init!(st::_ResidentCUDAMPIES)
    return _dcp_operation(st, :initialize) do
        bath = _dcp_gpu(st, "initial ready particles") do
            _dcp_check_source(st)
            _dcp_storage(st)
            st.photo_stock === nothing || _dcp_photo_native_stock(st)
            (st.pair_supply === nothing || !st.initialized) ||
                throw(ArgumentError("MPI/CUDA pair supply already has an accepted phase"))
            _dcp_validate_particles(st, st.species)
            _ces_bath_phase(st, st.bath, st.step)
            _ces_bath_reinitialize(st)
        end
        bath === nothing || _dcp_agree(st.comm, "initial velocity bath epoch", bath)
        _dcp_solve!(st, st.candidate, st.species)
        # Initial particles retain their loaded integer velocities.
        st.fields, st.candidate = st.candidate, st.fields
        st.time, st.step, st.last_dt = zero(st.time), 0, zero(st.last_dt)
        st.transfer = (0, 0)
        st.winding = _dcp_empty_winding(st.configuration)
        st.bath = bath
        st.bath_binding = bath
        st.initialized = true
        st
    end
end

function _CH.step!(st::_ResidentCUDAMPIES; dt::Real = st.configuration.dt)
    return _dcp_operation(st, :step) do
        h, clocks = _dcp_stage(st, "fixed phase and timestep") do
            resolved = _dcp_duration(typeof(st.configuration.dt), dt, st.configuration.dt)
            _cye_phase(st.initialized, st.time, st.step, st.last_dt, st.configuration.dt)
            resolved, (st.time, st.step, st.last_dt, st.bath, st.pair_supply)
        end
        _dcp_agree(st.comm, "fixed phase and timestep", (h, clocks))
        _dcp_gpu(st, "accepted resident boundary") do
            _dcp_ready(st)
        end
        _ch_zero(h) && return st
        time, step, bath_step, pair_supply = _dcp_stage(st, "next clock") do
            new_time, new_step = _CH._validated_step_clock(st.time, st.step, h)
            counter =
                st.bath === nothing ? nothing :
                _CH._counter_cell_word("velocity bath step", new_step, 1)
            source = st.photo_stock === nothing ? _dcp_pair_proposal(st, new_time) : nothing
            new_time, new_step, counter, source
        end
        optical_prefixes = nothing
        if st.photo_stock !== nothing
            pair_supply, optical_prefixes = _dcp_photo_proposal(st, time)
        end
        arbitrary = _dcp_is_arbitrary(st.configuration)
        shape = _dcp_shape(st.configuration)
        opening = _dcp_exchange_faces(st, st.fields.Ex, shape)
        packed = if arbitrary
            _dcp_prepare_general!(st, h, shape, opening)
        else
            _dcp_prepare_migration!(st, h, shape, opening)
        end
        received = arbitrary ? _dcp_route_general(st, packed) : _dcp_arrivals(st, packed)
        settled = _dcp_settle!(st, packed, received)
        transfer_balance = _DCPMPI.Allreduce(settled.balance, +, st.comm)
        all(iszero, transfer_balance) ||
            throw(ArgumentError("MPI/CUDA slab global migration inventory is inconsistent"))
        winding = arbitrary ? _dcp_winding_report(st, packed) : nothing
        _dcp_solve!(st, st.candidate, settled.particles, settled.workspace)
        closing = _dcp_exchange_faces(st, st.candidate.Ex, shape)
        _dcp_gpu(st, "final kicks") do
            cfg, slab = st.configuration, st.slab
            for (s, ps) in enumerate(settled.particles)
                _ch_launch!(
                    st,
                    "slab final half-kick",
                    _dcp_finish!,
                    length(ps.weight),
                    ps.v[1],
                    only(ps.x),
                    st.candidate.Ex,
                    cfg.half_kick[s],
                    only(cfg.L),
                    only(cfg.dx),
                    only(cfg.n),
                    slab.lower,
                    slab.upper,
                    shape,
                    closing,
                )
            end
            _dcp_validate_particles(st, settled.particles)
            _ch_launch!(
                st,
                "slab candidate fields",
                _ch_vector_values!,
                _dcp_count(slab),
                _ces_arrays(st.candidate),
            )
            nothing
        end
        bath, bath_rows = _dcp_bath_candidate(st, settled.particles, bath_step)
        particles, workspace = _dcp_grow_pair_supply(st, settled, pair_supply, optical_prefixes)
        binding, recycled, pair_rows = _dcp_gpu(st, "publication preparation") do
            next_binding = [_cx_binding(ps) for ps in particles]
            next_recycled = _dcp_recycle(st.species)
            rows = if pair_supply === nothing
                nothing
            else
                ids = _dcp_bath_bind(particles, st.pair_rows, nothing)
                _dcp_pair_seal(st, ids, particles, pair_supply)
                ids
            end
            next_binding, next_recycled, rows
        end
        _dcp_commit!(
            st,
            particles,
            st.candidate,
            st.fields,
            _dcp_geometry(st),
            binding,
            recycled,
            workspace,
            time,
            step,
            h,
            settled.transfer,
            winding,
            bath,
            bath_rows,
            pair_supply,
            pair_rows,
        )
    end
end

_CH.step!(st::_ResidentCUDAMPIES, dt::Real) = _CH.step!(st; dt)

function Base.close(st::_ResidentCUDAMPIES)
    st.closed && return nothing
    return _dcp_operation(st, :close) do
        _DCPMPI.free(st.comm)
        st.closed = true
        nothing
    end
end

include("arbitrary.jl")
