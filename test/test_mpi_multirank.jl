using HybridPlasmaPIC, Test
import MPI

HybridPlasmaPIC.ensure_mpi_initialized!()

const WORLD = MPI.COMM_WORLD
const WORLD_SIZE = MPI.Comm_size(WORLD)
const WORLD_RANK = MPI.Comm_rank(WORLD)
const _MULTIRANK_STATUS = GPUAwareMPIStatus(false, false, false, :test, "host-only multi-rank test")

function _multirank_layout(n::Integer)
    n == 2 && return LogicalRankLayout((2,); periodic = (false,))
    n == 4 && return LogicalRankLayout((2, 2); periodic = (true, false))
    n == 8 && return LogicalRankLayout((2, 2, 2); periodic = (true, true, true))
    return nothing
end

function _multirank_with_ctx(f, layout)
    c = create_cartesian_communicator(layout; comm = WORLD, reorder = false)
    try
        return f(c)
    finally
        free_mpi_communicator!(c)
    end
end

function _cart_rank_for_logical(ctx, logical_rank)
    logical_rank === nothing && return MPI.PROC_NULL
    coords = rank_coords(ctx.layout, logical_rank)
    return MPI.Cart_rank(ctx.comm, [coords[d] - 1 for d = 1:length(coords)])
end

function _particle_diagnostics(ps::ParticleSet{D,Float64}) where {D}
    return (number = sum(ps.weight), momentum = total_momentum(ps), kinetic = kinetic_energy(ps))
end

# Rank-summed diagnostics must match the serial run to a few roundings.
function _multirank_check_diagnostics(ps, ctx, serial)
    reduced = mpi_allreduce_diagnostics(
        _particle_diagnostics(ps),
        ctx;
        op = :sum,
        gpu_status = _MULTIRANK_STATUS,
    )
    expected = _particle_diagnostics(serial)
    tol = 64eps(Float64)
    @test reduced.number ≈ expected.number rtol = 32eps(Float64)
    for c = 1:3
        @test reduced.momentum[c] ≈ expected.momentum[c] rtol = tol atol = tol
    end
    @test reduced.kinetic ≈ expected.kinetic rtol = tol
end

function _budget_reference_state(::Val{D}; total::Integer = 120) where {D}
    g = FourierGrid(ntuple(d -> 16 + 2d, D), ntuple(d -> 9.0 + d, D))
    ps = ParticleSet{D,Float64}(total; q = 1.0, m = 1.25)
    denom = total + 17
    for p = 1:total
        for d = 1:D
            ps.x[d][p] = ((mod(p * (2d + 1) + 7d, denom) + 0.25) / denom) * g.L[d]
        end
        ps.v[1][p] = (isodd(p) ? 0.83 : -0.47) + 0.001p
        ps.v[2][p] = (mod(p, 3) == 0 ? -0.61 : 0.28) + 0.0005p
        ps.v[3][p] = (mod(p, 4) < 2 ? 0.39 : -0.52) - 0.0003p
        ps.weight[p] = 0.75 + 0.01 * mod(p, 11)
        ps.id[p] = UInt64(10_000 + p)
        ps.tag[p] = UInt32(20_000 + p)
    end
    return g, ps
end

function _copy_particle_subset(ps::ParticleSet{D,T}, idx::AbstractVector{<:Integer}) where {D,T}
    out = ParticleSet{D,T}(length(idx); q = ps.q, m = ps.m)
    foreach((o, s) -> o .= s[idx], out.x, ps.x)
    foreach((o, s) -> o .= s[idx], out.v, ps.v)
    out.weight .= ps.weight[idx]
    out.id .= ps.id[idx]
    out.tag .= ps.tag[idx]
    return out
end

function _rank_budget_particles(serial::ParticleSet{D}, g, layout, rank) where {D}
    idx = [
        p for p = 1:nparticles(serial) if
        rank_of_position(ntuple(d -> serial.x[d][p], D), g, layout) == rank
    ]
    return _copy_particle_subset(serial, idx)
end

function _advance_ballistic_periodic!(ps::ParticleSet{D,T}, g::FourierGrid{D,T}, dt) where {D,T}
    @inbounds for p = 1:nparticles(ps), d = 1:D
        ps.x[d][p] += T(dt) * ps.v[d][p]
    end
    apply_periodic!(ps, ntuple(_ -> zero(T), D), g.L)
    return ps
end

_agreement_grid(::Val{1}) = FourierGrid((16,), (2π,))
_agreement_grid(::Val{2}) = FourierGrid((8, 6), (2π, 2π))
_agreement_grid(::Val{3}) = FourierGrid((6, 6, 6), (2π, 2π, 2π))

function _field_coupled_reference_state(::Val{D}) where {D}
    g = _agreement_grid(Val(D))
    ps = ParticleSet{D,Float64}(prod(g.n); q = 1.0, m = 1.0)
    for (p, I) in enumerate(CartesianIndices(g.n))
        coords = ntuple(d -> (I[d] - 0.5) * g.dx[d], D)
        for d = 1:D
            ps.x[d][p] = coords[d]
        end
        x = coords[1]
        y = D >= 2 ? coords[2] : 0.0
        z = D >= 3 ? coords[3] : 0.0
        ps.v[1][p] = 0.03 * sin(x) + 0.01 * cos(y)
        ps.v[2][p] = 0.02 * cos(x) + 0.005 * sin(z)
        ps.v[3][p] = -0.015 * sin(x + y)
        ps.weight[p] = prod(g.dx)
        ps.id[p] = UInt64(30_000 + p)
        ps.tag[p] = UInt32(40_000 + p)
    end
    return g, ps
end

# Isothermal CIC stepper with a sheared, x-dependent B.
function _multirank_stepper(g::FourierGrid{D,T}, n) where {D,T}
    st = HybridStepper(g, HybridModel(IsothermalElectrons(0.03); nfloor = 1e-5), CIC(), n)
    foreach(B -> fill!(B, zero(T)), st.fields.B)
    for I in CartesianIndices(g.n)
        x = (I[1] - 1) * g.dx[1]
        st.fields.B[2][I] = T(0.01) * sin(T(2) * x)
        st.fields.B[3][I] = one(T) + T(0.02) * cos(x)
    end
    return st
end

function _max_field_error(a::HybridFields{D,T}, b::HybridFields{D,T}) where {D,T}
    err = max(maximum(abs, a.n .- b.n), maximum(abs, a.pe .- b.pe), maximum(abs, a.ninv .- b.ninv))
    for d = 1:D
        err = max(err, maximum(abs, a.gradp[d] .- b.gradp[d]))
    end
    for c = 1:3, name in (:ui, :B, :E, :J)
        err = max(err, maximum(abs, getfield(a, name)[c] .- getfield(b, name)[c]))
    end
    return err
end

# Face-migration particles encode (source rank, axis, side) in their id and payload.
_face_side_code(offset) = offset < 0 ? 1 : 2
_face_particle_id(source, axis, offset) = UInt64(100 * source + 10 * axis + _face_side_code(offset))

function _set_particle_fields!(ps::ParticleSet{D,Float64}, p, source, axis, offset) where {D}
    side = _face_side_code(offset)
    id = _face_particle_id(source, axis, offset)
    ps.id[p] = id
    ps.tag[p] = UInt32(1000 + id)
    ps.weight[p] = 1.0 + source / 10.0 + axis / 100.0 + side / 1000.0
    ps.v[1][p], ps.v[2][p], ps.v[3][p] = source, axis, side
    return ps
end

function _expected_face_ids(layout::LogicalRankLayout{D}, dest) where {D}
    ids = UInt64[]
    for source = 1:nranks(layout)
        coords = rank_coords(layout, source)
        for axis = 1:D, offset in (-1, 1)
            target = ntuple(d -> d == axis ? coords[d] + offset : coords[d], D)
            if rank_index(layout, target) == dest
                push!(ids, _face_particle_id(source, axis, offset))
            end
        end
    end
    return sort!(ids)
end

function _assert_face_particle_fields(ps::ParticleSet{D,Float64}) where {D}
    for p = 1:nparticles(ps)
        n = Int(ps.id[p])
        source, axis, side = n ÷ 100, (n % 100) ÷ 10, n % 10
        @test ps.tag[p] == UInt32(1000 + ps.id[p])
        @test ps.weight[p] ≈ 1.0 + source / 10.0 + axis / 100.0 + side / 1000.0
        @test (ps.v[1][p], ps.v[2][p], ps.v[3][p]) == (source, axis, side)
    end
end

_halo_field(rank) =
    [100.0 * rank + 1.0, 10.0 * rank, 10.0 * rank + 1.0, 10.0 * rank + 2.0, 100.0 * rank + 2.0]
_halo_moment(rank) =
    [200.0 * rank + 1.0, 20.0 * rank, 20.0 * rank + 1.0, 20.0 * rank + 2.0, 200.0 * rank + 2.0]
_halo_matrix(rank; scale) = [scale * rank + 10.0 * i + j for i = 1:5, j = 1:3]

# The MPI exchange on this rank's copy must reproduce the serial exchange over all ranks.
function _multirank_check_halo(serial!, mpi!, reference, ctx; kw...)
    local_data = deepcopy(reference[ctx.logical_rank])
    expected = deepcopy(reference)
    expected_stats = serial!(expected, ctx.layout; halo = 1, kw...)
    @test mpi!(local_data, ctx; halo = 1, kw...) == expected_stats
    @test local_data == expected[ctx.logical_rank]
end

@testset "multi-rank MPI launcher guard" begin
    if WORLD_SIZE == 1
        @test WORLD_RANK == 0
        @info "test_mpi_multirank.jl validates real multi-rank MPI only under mpiexec -n 2, -n 4, or -n 8"
    else
        @test WORLD_SIZE in (2, 4, 8)
    end
end

if WORLD_SIZE in (2, 4, 8)
    @testset "Cartesian creation agrees before entering MPI size=$WORLD_SIZE" begin
        root = WORLD_RANK == 0
        for ranks in (
            root ? (1,) : (WORLD_SIZE,),
            root ? (1, WORLD_SIZE) : (WORLD_SIZE,),
            root ? (1, WORLD_SIZE) : (WORLD_SIZE, 1),
        )
            @test_throws ArgumentError create_cartesian_communicator(LogicalRankLayout(ranks))
        end
        layout = LogicalRankLayout((WORLD_SIZE,); periodic = (root,))
        @test_throws ArgumentError create_cartesian_communicator(layout)
        shared = LogicalRankLayout((WORLD_SIZE,))
        @test_throws ArgumentError create_cartesian_communicator(shared; reorder = root)
    end

    _multirank_with_ctx(_multirank_layout(WORLD_SIZE)) do ctx
        D = length(ctx.coords)

        @testset "real MPI Cartesian mapping size=$WORLD_SIZE" begin
            coords0 = [ctx.coords[d] - 1 for d = 1:D]
            @test (ctx.mpi_size, MPI.Comm_size(ctx.comm)) == (WORLD_SIZE, WORLD_SIZE)
            @test ctx.mpi_rank == MPI.Comm_rank(ctx.comm)
            @test rank_index(ctx.layout, ctx.coords) == ctx.logical_rank
            @test rank_coords(ctx.layout, ctx.logical_rank) == ctx.coords
            @test MPI.Cart_coords(ctx.comm, ctx.mpi_rank) == coords0
            @test MPI.Cart_rank(ctx.comm, coords0) == ctx.mpi_rank
            @test sort(MPI.Allgather(ctx.logical_rank, ctx.comm)) == collect(1:WORLD_SIZE)
            @test sort(MPI.Allgather(ctx.mpi_rank, ctx.comm)) == collect(0:(WORLD_SIZE-1))
            for axis = 1:D
                source, dest = MPI.Cart_shift(ctx.comm, axis - 1, 1)
                @test source == _cart_rank_for_logical(ctx, mpi_cartesian_neighbor(ctx, axis, -1))
                @test dest == _cart_rank_for_logical(ctx, mpi_cartesian_neighbor(ctx, axis, 1))
            end
        end

        @testset "rank bounds classify local midpoint size=$WORLD_SIZE" begin
            g = FourierGrid(ntuple(d -> 4 * WORLD_SIZE + d, D), ntuple(d -> 10.0 + d, D))
            bounds = rank_bounds(g, ctx.layout, ctx.logical_rank)
            midpoint = ntuple(d -> 0.5 * (bounds.lo[d] + bounds.hi[d]), D)
            owner = rank_of_position(midpoint, g, ctx.layout)
            @test owner == ctx.logical_rank
            @test sort(MPI.Allgather(owner, ctx.comm)) == collect(1:WORLD_SIZE)
        end

        @testset "real MPI diagnostic allreduce size=$WORLD_SIZE" begin
            local_value(r) =
                (rank = r, vector = Float64[r, r^2, (-1)^r], nested = (lo = r, hi = -r))
            expected_locals = [local_value(r) for r = 1:WORLD_SIZE]
            # The old leaf-at-a-time reduction silently paired different
            # named quantities, or stranded peers on a missing leaf.
            root = ctx.mpi_rank == 0
            for mismatched in (
                root ? (n = 2, e = 3) : (e = 3, n = 2),
                root ? (1, 2) : (1,),
                root ? zeros(Float32, 2) : zeros(2),
                root ? zeros(2, 3) : zeros(3, 2),
                root ? (1, "invalid") : (1, 2),
                root ? true : 1,
                root ? trues(1) : ones(Int, 1),
            )
                @test_throws ArgumentError mpi_allreduce_diagnostics(mismatched, ctx)
            end
            @test_throws ArgumentError mpi_allreduce_diagnostics(1.0, ctx; op = root ? :min : :sum)
            @test_throws ArgumentError mpi_allreduce_diagnostics(1.0im, ctx; op = :max)
            @test mpi_allreduce_diagnostics((1.0im, ()), ctx) == (WORLD_SIZE * 1.0im, ())
            flags = (true, BitVector([root, !root, true]))
            counts = mpi_allreduce_diagnostics(flags, ctx)
            @test counts[1] === WORLD_SIZE
            @test counts[2] == [1, WORLD_SIZE - 1, WORLD_SIZE]
            @test mpi_allreduce_diagnostics(flags, ctx; op = :min) == (true, [false, false, true])
            @test mpi_allreduce_diagnostics(flags, ctx; op = :max) == (true, trues(3))
            charge = root ? typemax(Int) // 1 : 1 // 1
            @test_throws OverflowError mpi_allreduce_diagnostics((charge, 1.0), ctx)
            exact = ctx.logical_rank // WORLD_SIZE
            total = (WORLD_SIZE + 1) // 2
            @test mpi_allreduce_diagnostics((exact, [exact, -exact]), ctx) ==
                  (total, [total, -total])
            @test mpi_allreduce_diagnostics(exact, ctx; op = :min) == 1 // WORLD_SIZE
            @test isempty(mpi_allreduce_diagnostics(Rational{Int}[], ctx))
            for op in (:sum, :min, :max)
                @test mpi_allreduce_diagnostics(
                    local_value(ctx.logical_rank),
                    ctx;
                    op,
                    gpu_status = _MULTIRANK_STATUS,
                ) == reduce_diagnostics(expected_locals; op)
            end
        end

        @testset "destination-routed MPI byte transport size=$WORLD_SIZE" begin
            dest = mod(ctx.mpi_rank + 1, WORLD_SIZE)
            source = mod(ctx.mpi_rank - 1, WORLD_SIZE)
            send_chunks = [UInt8[] for _ = 1:WORLD_SIZE]
            send_chunks[dest+1] = UInt8[0x40+UInt8(ctx.mpi_rank)]
            recv_chunks = HybridPlasmaPIC._mpi_alltoallv_bytes(send_chunks, ctx.comm)
            for rank0 = 0:(WORLD_SIZE-1)
                @test recv_chunks[rank0+1] == (rank0 == source ? UInt8[0x40+UInt8(rank0)] : UInt8[])
            end
        end

        @testset "real MPI slab halo exchanges size=$WORLD_SIZE" begin
            fh = (exchange_field_halos!, mpi_exchange_field_halos!)
            gm = (exchange_ghost_moments!, mpi_exchange_ghost_moments!)
            # Nonperiodic 1-D slab: tuples of fields (with ghost fill) and of moments.
            _multirank_with_ctx(LogicalRankLayout((WORLD_SIZE,); periodic = (false,))) do sc
                pair_ref(f) = [(f(r), f(r) .+ 1000.0) for r = 1:WORLD_SIZE]
                _multirank_check_halo(fh..., pair_ref(_halo_field), sc; fill_value = -99.0)
                _multirank_check_halo(gm..., pair_ref(_halo_moment), sc)

                # Validate every component before the first transfer. These
                # paths used to leave peers waiting on a missing message.
                root = sc.mpi_rank == 0
                first_field = _halo_field(sc.logical_rank)
                before = copy(first_field)
                paired = (first_field, root ? first_field : copy(first_field))
                @test_throws ArgumentError mpi_exchange_ghost_moments!(paired, sc)
                @test first_field == before
                short = zeros(root ? 2 : 5)
                @test_throws DimensionMismatch mpi_exchange_field_halos!((first_field, short), sc)
                @test first_field == before
                fields = root ? (first_field,) : (first_field, short)
                @test_throws DimensionMismatch mpi_exchange_ghost_moments!(fields, sc)
                @test first_field == before
                typed = root ? Float32.(first_field) : first_field
                @test_throws DimensionMismatch mpi_exchange_field_halos!(typed, sc)
                exchange! = root ? mpi_exchange_field_halos! : mpi_exchange_ghost_moments!
                @test_throws DimensionMismatch exchange!(first_field, sc)
                @test_throws DimensionMismatch mpi_exchange_ghost_moments!(
                    first_field,
                    sc;
                    halo = root ? typemax(Int) ÷ 2 : 1,
                )
                @test first_field == before
                _multirank_check_halo(gm..., pair_ref(_halo_moment), sc; clear_ghosts = false)
            end
            # Periodic 1-D slab: single vectors.
            _multirank_with_ctx(LogicalRankLayout((WORLD_SIZE,); periodic = (true,))) do sc
                _multirank_check_halo(fh..., [_halo_field(r) for r = 1:WORLD_SIZE], sc)
                _multirank_check_halo(gm..., [_halo_moment(r) for r = 1:WORLD_SIZE], sc)
                uneven = [collect((10r+1):(11r+2)) for r = 1:WORLD_SIZE]
                _multirank_check_halo(fh..., uneven, sc)
                _multirank_check_halo(gm..., uneven, sc)
            end
            # 2-D slab of matrices, then a transverse-count mismatch that must reject collectively.
            _multirank_with_ctx(LogicalRankLayout((WORLD_SIZE, 1); periodic = (false, true))) do sc
                fields = [_halo_matrix(r; scale = 1000.0) for r = 1:WORLD_SIZE]
                moments = [_halo_matrix(r; scale = 2000.0) for r = 1:WORLD_SIZE]
                _multirank_check_halo(fh..., fields, sc; fill_value = -77.0)
                _multirank_check_halo(gm..., moments, sc)

                ntrans = sc.logical_rank == 1 ? 2 : 3
                bad_field = fill(Float64(sc.logical_rank), 5, ntrans)
                @test_throws DimensionMismatch mpi_exchange_field_halos!(bad_field, sc; halo = 1)
                bad_moment = fill(10.0 * sc.logical_rank, 5, ntrans)
                @test_throws DimensionMismatch mpi_exchange_ghost_moments!(bad_moment, sc; halo = 1)
                # Equal face element counts with incompatible physical shapes.
                width = sc.mpi_rank == 0 ? 1 : 2
                slab = zeros(6, 4 ÷ width)
                @test_throws DimensionMismatch mpi_exchange_field_halos!(slab, sc; halo = width)
            end
        end

        @testset "time-advanced MPI particle budgets invariant size=$WORLD_SIZE" begin
            periodic = ntuple(_ -> true, D)
            _multirank_with_ctx(LogicalRankLayout(ctx.layout.ranks; periodic)) do bc
                g, serial = _budget_reference_state(Val(D))
                ps = _rank_budget_particles(serial, g, bc.layout, bc.logical_rank)
                dt, moved_total = 0.37, 0
                for _ = 1:9
                    _advance_ballistic_periodic!(ps, g, dt)
                    _advance_ballistic_periodic!(serial, g, dt)
                    stats = mpi_migrate_particles!(ps, g, bc)
                    @test stats.lost == 0
                    moved_total += stats.moved
                    for p = 1:nparticles(ps)
                        pos = ntuple(d -> ps.x[d][p], D)
                        @test rank_of_position(pos, g, bc.layout) == bc.logical_rank
                    end
                end
                @test moved_total > 0
                @test MPI.Allreduce(nparticles(ps), +, bc.comm) == nparticles(serial)
                _multirank_check_diagnostics(ps, bc, serial)
            end
        end

        @testset "field-coupled MPI agreement with serial HybridStepper size=$WORLD_SIZE" begin
            g, serial = _field_coupled_reference_state(Val(D))
            local_ps = _rank_budget_particles(serial, g, ctx.layout, ctx.logical_rank)
            serial_st = _multirank_stepper(g, nparticles(serial))
            mpi_st = _multirank_stepper(g, nparticles(local_ps))
            init!(serial_st, serial)
            mpi_init!(mpi_st, local_ps, ctx; gpu_status = _MULTIRANK_STATUS)
            @test _max_field_error(mpi_st.fields, serial_st.fields) < 2.0e-12
            # A zero interval must not let one rank return while peers enter
            # deposition. A one-rank stalled clock must also reject everywhere.
            initial = deepcopy((local_ps.x, local_ps.v, mpi_st.fields))
            mixed = ctx.mpi_rank == 0 ? local_ps : [local_ps]
            @test_throws ArgumentError mpi_compute_moments!(
                mpi_st.fields,
                mixed,
                g,
                CIC(),
                mpi_st.model.nfloor,
                ctx;
                gpu_status = _MULTIRANK_STATUS,
            )
            @test_throws ArgumentError mpi_init!(mpi_st, mixed, ctx; gpu_status = _MULTIRANK_STATUS)
            # Different precision or cell counts must never reach a typed
            # collective. A different physical box or shape would otherwise
            # silently combine incompatible moments of the same size.
            root = ctx.mpi_rank == 0
            for defect in (:precision, :counts, :lengths, :shape)
                T = root && defect === :precision ? Float32 : Float64
                n = root && defect === :counts ? g.n .+ 2 : g.n
                L = root && defect === :lengths ? g.L .* 2 : T.(g.L)
                grid = FourierGrid(n, L)
                fields = HybridFields{D,T}(n)
                fill!(fields.n, T(7))
                empty_ps = ParticleSet{D,T}(0)
                shape = root && defect === :shape ? TSC() : CIC()
                @test_throws ArgumentError mpi_compute_moments!(
                    fields,
                    empty_ps,
                    grid,
                    shape,
                    mpi_st.model.nfloor,
                    ctx;
                    gpu_status = _MULTIRANK_STATUS,
                )
                @test all(==(T(7)), fields.n)
                if defect !== :shape
                    @test_throws ArgumentError mpi_migrate_particles!(empty_ps, grid, ctx)
                end
            end
            saved_model = mpi_st.model
            if root
                mpi_st.model = HybridModel(IsothermalElectrons(0.04); nfloor = saved_model.nfloor)
            end
            @test_throws ArgumentError mpi_init!(
                mpi_st,
                local_ps,
                ctx;
                gpu_status = _MULTIRANK_STATUS,
            )
            @test_throws ArgumentError mpi_step!(
                mpi_st,
                local_ps,
                ctx,
                0.025;
                gpu_status = _MULTIRANK_STATUS,
            )
            mpi_st.model = saved_model
            for defect in (:zero, :clock, :migration, :cycles)
                first_rank = ctx.mpi_rank == 0
                t0 = first_rank && defect === :clock ? 1.0 : 0.0
                mpi_st.time[] = t0
                dt = first_rank && defect === :zero ? 0.0 : eps(1.0) / 4
                @test_throws ArgumentError mpi_step!(
                    mpi_st,
                    local_ps,
                    ctx,
                    dt;
                    NB = first_rank && defect === :cycles ? 1 : 2,
                    migrate_particles = !(first_rank && defect === :migration),
                    gpu_status = _MULTIRANK_STATUS,
                )
                @test mpi_st.time[] == t0 && mpi_st.step[] == 0
                @test (local_ps.x, local_ps.v) == (initial[1], initial[2])
                @test iszero(_max_field_error(mpi_st.fields, initial[3]))
                mpi_st.time[] = 0.0
            end
            for _ = 1:3
                step!(serial_st, serial, 0.025; NB = 2)
                mpi_step!(mpi_st, local_ps, ctx, 0.025; NB = 2, gpu_status = _MULTIRANK_STATUS)
                @test _max_field_error(mpi_st.fields, serial_st.fields) < 2.0e-10
                _multirank_check_diagnostics(local_ps, ctx, serial)
            end
        end

        @testset "distributed MPI checkpoint restart bitmatch size=$WORLD_SIZE" begin
            g, serial = _field_coupled_reference_state(Val(D))
            local_ps = _rank_budget_particles(serial, g, ctx.layout, ctx.logical_rank)
            mpi_st = _multirank_stepper(g, nparticles(local_ps))
            mpi_init!(mpi_st, local_ps, ctx; gpu_status = _MULTIRANK_STATUS)
            advance!(st, ps) = mpi_step!(st, ps, ctx, 0.025; NB = 2, gpu_status = _MULTIRANK_STATUS)
            foreach(_ -> advance!(mpi_st, local_ps), 1:2)

            dir = joinpath(tempdir(), "HybridPlasmaPIC_mpi_checkpoint_size$(WORLD_SIZE)")
            ctx.mpi_rank == 0 && rm(dir; recursive = true, force = true)
            MPI.Barrier(ctx.comm)
            saved_model = mpi_st.model
            if ctx.mpi_rank == 0
                mpi_st.model = HybridModel(IsothermalElectrons(0.04); nfloor = saved_model.nfloor)
            end
            @test_throws ArgumentError save_mpi_checkpoint(dir, mpi_st, local_ps, ctx)
            @test !ispath(dir)
            mpi_st.model = saved_model
            @test isfile(save_mpi_checkpoint(dir, mpi_st, local_ps, ctx))

            restart_ps = ParticleSet{D,Float64}(1; q = local_ps.q, m = local_ps.m)
            restart_st = HybridStepper(g, mpi_st.model, mpi_st.shape, 1)
            load_mpi_checkpoint!(restart_st, restart_ps, dir, ctx)
            n = nparticles(local_ps)
            @test nparticles(restart_ps) == n
            @test length(restart_st.work) == n
            @test all(length.(restart_st.Ep) .== n) && all(length.(restart_st.Bp) .== n)
            @test all(length.(restart_st.xmid) .== n)
            # Restored state matches, and so does migrating continuation (bitwise).
            for continuation_step = 0:3
                if continuation_step > 0
                    advance!(mpi_st, local_ps)
                    advance!(restart_st, restart_ps)
                end
                @test (restart_st.step[], restart_st.time[]) == (mpi_st.step[], mpi_st.time[])
                @test restart_ps.x == local_ps.x
                @test restart_ps.v == local_ps.v
                @test (restart_ps.weight, restart_ps.id, restart_ps.tag) ==
                      (local_ps.weight, local_ps.id, local_ps.tag)
                @test restart_st.fields.B == mpi_st.fields.B
                @test restart_st.fields.E == mpi_st.fields.E
            end

            MPI.Barrier(ctx.comm)
            ctx.mpi_rank == 0 && rm(dir; recursive = true, force = true)
            MPI.Barrier(ctx.comm)
        end

        if WORLD_SIZE == 2
            @testset "real MPI particle migration nonperiodic slab size=2" begin
                g = FourierGrid((8,), (8.0,))
                ps = ParticleSet{1,Float64}(2)
                ps.x[1] .= ctx.logical_rank == 1 ? [-0.05, 4.25] : [3.75, 8.05]
                for (p, offset) in enumerate((-1, 1))
                    _set_particle_fields!(ps, p, ctx.logical_rank, 1, offset)
                end
                stats = mpi_migrate_particles!(ps, g, ctx)
                @test stats == (moved = 2, lost = 2, sent = 1, received = 1)
                @test nparticles(ps) == 1
                expected_id =
                    ctx.logical_rank == 1 ? _face_particle_id(2, 1, -1) : _face_particle_id(1, 1, 1)
                @test ps.id == [expected_id]
                @test rank_of_position((ps.x[1][1],), g, ctx.layout) == ctx.logical_rank
                _assert_face_particle_fields(ps)
            end

            @testset "real MPI particle migration rejects species mismatch before mutation size=2" begin
                g = FourierGrid((8,), (8.0,))
                ps = ParticleSet{1,Float64}(1; q = Float64(ctx.logical_rank), m = 1.0)
                x0 = ctx.logical_rank == 1 ? 4.25 : 3.75
                ps.x[1][1] = x0
                ps.id[1] = UInt64(900 + ctx.logical_rank)
                @test_throws ArgumentError mpi_migrate_particles!(ps, g, ctx)
                @test nparticles(ps) == 1
                @test ps.x[1][1] == x0
                @test ps.id == UInt64[900+ctx.logical_rank]
            end
        end

        if WORLD_SIZE == 8
            @testset "real MPI particle migration across every 3D face size=8" begin
                g = FourierGrid((16, 18, 20), (8.0, 9.0, 10.0))
                b = rank_bounds(g, ctx.layout, ctx.logical_rank)
                ps = ParticleSet{3,Float64}(6)
                for (p, (axis, offset)) in enumerate(((a, o) for a = 1:3 for o in (-1, 1)))
                    for d = 1:3
                        width = b.hi[d] - b.lo[d]
                        ps.x[d][p] =
                            d != axis ? 0.5 * (b.lo[d] + b.hi[d]) :
                            offset < 0 ? b.lo[d] - 0.125 * width : b.hi[d] + 0.125 * width
                    end
                    _set_particle_fields!(ps, p, ctx.logical_rank, axis, offset)
                end
                stats = mpi_migrate_particles!(ps, g, ctx)
                @test stats == (moved = 8 * 6, lost = 0, sent = 6, received = 6)
                @test sort(ps.id) == _expected_face_ids(ctx.layout, ctx.logical_rank)
                for p = 1:nparticles(ps)
                    pos = ntuple(d -> ps.x[d][p], 3)
                    @test rank_of_position(pos, g, ctx.layout) == ctx.logical_rank
                    @test all(d -> 0.0 <= pos[d] < g.L[d], 1:3)
                end
                _assert_face_particle_fields(ps)
            end
        end
    end
end

include("test_mpi_checkpoint.jl")
include("test_mpi_checkpoint_collections.jl")
include("test_moment_storage_mpi.jl")
include("test_migration_storage_mpi.jl")
include("test_periodic_migration_mpi.jl")
include("test_multispecies_mpi.jl")

if !("--core-only" in ARGS)
    include("test_evolving_pressure_mpi.jl")
end
