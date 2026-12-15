# One-rank MPI API: communicator setup, serial-reference parity, buffer staging,
# diagnostics reductions and pre-mutation validation. Checkpoint round trips are
# covered in test_mpi_checkpoint.jl and test_mpi_checkpoint_collections.jl.
using HybridPlasmaPIC, Test
import MPI

struct WrappedMPIArray{T,N,A<:Array{T,N}} <: AbstractArray{T,N}
    data::A
end

Base.size(A::WrappedMPIArray) = size(A.data)
Base.axes(A::WrappedMPIArray) = axes(A.data)
Base.IndexStyle(::Type{<:WrappedMPIArray}) = IndexLinear()
Base.getindex(A::WrappedMPIArray, i::Int) = A.data[i]
Base.getindex(A::WrappedMPIArray, I::Vararg{Int,N}) where {N} = A.data[I...]
Base.setindex!(A::WrappedMPIArray, v, i::Int) = (A.data[i] = v)
Base.setindex!(A::WrappedMPIArray, v, I::Vararg{Int,N}) where {N} = (A.data[I...] = v)

function _mpi_parity_particles(xs, vx; L = 10.0)
    ps = ParticleSet{1,Float64}(length(xs))
    ps.x[1] .= xs
    ps.v[1] .= vx
    ps.v[2] .= 2 .* vx
    ps.v[3] .= -vx
    ps.weight .= 1.0 .+ 0.1 .* eachindex(xs)
    ps.id .= UInt64.(100 .+ eachindex(xs))
    ps.tag .= UInt32.(200 .+ eachindex(xs))
    return ps
end

@testset "MPI initialization and dimensions" begin
    ensure_mpi_initialized!()
    @test mpi_initialized()
    @test mpi_comm_size() >= 1
    @test mpi_comm_rank() >= 0
    @test MPI_CHECKPOINT_SCHEMA_VERSION == 2
    @test prod(mpi_dims_create(1, 3)) == 1
    @test_throws ArgumentError mpi_dims_create(0, 2)
    @test_throws ArgumentError mpi_dims_create(1, 0)
    huge = big(typemax(Int)) + 1
    @test_throws ArgumentError mpi_dims_create(huge, 1)
    @test_throws ArgumentError mpi_dims_create(1, huge)
    beyond_mpi = Int64(typemax(Cint)) + 1
    @test_throws ArgumentError mpi_dims_create(beyond_mpi, 1)
    @test_throws ArgumentError mpi_dims_create(1, beyond_mpi)
end

@testset "MPI Cartesian communicator over logical layout" begin
    ensure_mpi_initialized!()
    layout = LogicalRankLayout((1, 1); periodic = (true, false))
    ctx = create_cartesian_communicator(layout; comm = MPI.COMM_SELF)
    try
        @test ctx.layout == layout
        @test (ctx.mpi_rank, ctx.mpi_size, ctx.coords, ctx.logical_rank) == (0, 1, (1, 1), 1)
        @test mpi_cartesian_neighbor(ctx, 1, 1) == 1
        @test mpi_cartesian_neighbor(ctx, 1, -1) == 1
        @test mpi_cartesian_neighbor(ctx, 2, 1) === nothing
        @test mpi_cartesian_neighbor(ctx, 2, -1) === nothing
        @test_throws ArgumentError mpi_cartesian_neighbor(ctx, 0, 1)
        huge = big(typemax(Int)) + 1
        @test_throws ArgumentError mpi_cartesian_neighbor(ctx, huge, 1)
        @test_throws ArgumentError mpi_cartesian_neighbor(ctx, 1, huge)

        desc = mpi_rank_layout_description(ctx)
        parts = ("mpi;ranks=1", "dims=(1,1)", "coords=(0,0)", "periodic=(true,false)", "mpi_rank=0")
        @test all(part -> occursin(part, desc), parts)
        @test capture_metadata(; rng_seed = 7, rank_layout = desc).rank_layout == desc
    finally
        free_mpi_communicator!(ctx)
    end

    mismatch = LogicalRankLayout((2,); periodic = (true,))
    @test_throws ArgumentError create_cartesian_communicator(mismatch; comm = MPI.COMM_SELF)
end

@testset "one-rank MPI layout agrees with serial reference operations" begin
    ensure_mpi_initialized!()
    g = FourierGrid((8,), (10.0,))
    layout = LogicalRankLayout((1,); periodic = (true,))
    ctx = create_cartesian_communicator(layout; comm = MPI.COMM_SELF)
    try
        @test ctx.logical_rank == 1
        @test rank_bounds(g, ctx.layout, ctx.logical_rank) == (lo = (0.0,), hi = (10.0,))

        field = [[-1.0, 10.0, 11.0, 12.0, 13.0, -2.0]]
        @test exchange_field_halos!(field, ctx.layout; halo = 1) == (exchanged = 0, filled = 0)
        @test field[1] == [-1.0, 10.0, 11.0, 12.0, 13.0, -2.0]
        mpi_field = copy(field[1])
        mpi_field_stats = mpi_exchange_field_halos!(mpi_field, ctx; halo = 1, fill_value = -99.0)
        @test mpi_field_stats == (exchanged = 0, filled = 0)
        @test mpi_field == field[1]
        huge = big(typemax(Int)) + 1
        @test_throws ArgumentError mpi_exchange_field_halos!(copy(field[1]), ctx; halo = huge)

        moments = [[2.0, 10.0, 11.0, 12.0, 3.0]]
        @test_throws ArgumentError exchange_ghost_moments!(copy.(moments), ctx.layout; halo = huge)
        @test exchange_ghost_moments!(moments, ctx.layout; halo = 1) == (exchanged = 0, dropped = 0)
        @test moments[1] == [2.0, 10.0, 11.0, 12.0, 3.0]
        mpi_moments = copy(moments[1])
        mpi_moment_stats = mpi_exchange_ghost_moments!(mpi_moments, ctx; halo = 1)
        @test mpi_moment_stats == (exchanged = 0, dropped = 0)
        @test mpi_moments == moments[1]

        serial = _mpi_parity_particles([9.9, 0.2, 5.0, 0.1], [1.0, -2.0, 0.5, 3.0])
        rank_particles = [_mpi_parity_particles([-0.1, 0.2, 5.0, 10.1], [1.0, -2.0, 0.5, 3.0])]
        @test migrate_particles!(rank_particles, g, ctx.layout) == (moved = 0, lost = 0)
        @test rank_particles[1].x[1] ≈ serial.x[1]
        @test rank_particles[1].v == serial.v
        @test rank_particles[1].weight == serial.weight
        @test rank_particles[1].id == serial.id
        @test rank_particles[1].tag == serial.tag

        local_value =
            (number = sum(rank_particles[1].weight), momentum = total_momentum(rank_particles[1]))
        mpi_reduced = mpi_allreduce_diagnostics(local_value, ctx; op = :sum)
        @test mpi_reduced.number ≈ reduce_diagnostics([local_value]; op = :sum).number
        @test all(mpi_reduced.momentum[c] ≈ total_momentum(serial)[c] for c = 1:3)

        bad = _mpi_parity_particles([-0.1, NaN], [1.0, 2.0])
        @test_throws ArgumentError mpi_migrate_particles!(bad, g, ctx)
        @test bad.x[1][1] == -0.1
        @test isnan(bad.x[1][2])
        @test bad.id == UInt64[101, 102]

        status = GPUAwareMPIStatus(false, false, false, :test, "host-only one-rank test")

        # Zero particle mass is rejected before any particle or gathered-field mutation.
        badmass = ParticleSet{1,Float64}(4; q = 1.0, m = 0.0)
        load_lattice_1d!(badmass, 0.0, 10.0)
        set_density_weight!(badmass, 1.0, g)
        st_bad = HybridStepper(g, HybridModel(IsothermalElectrons(0.0)), NGP(), nparticles(badmass))
        fill!(st_bad.fields.B[3], 1.0)
        mpi_init!(st_bad, badmass, ctx; gpu_status = status)
        x_bad0 = copy(badmass.x[1])
        v_bad0 = ntuple(c -> copy(badmass.v[c]), 3)
        Ep_bad0 = ntuple(c -> copy(st_bad.Ep[c]), 3)
        Bp_bad0 = ntuple(c -> copy(st_bad.Bp[c]), 3)
        @test_throws ArgumentError mpi_step!(st_bad, badmass, ctx, 0.1; NB = 1, gpu_status = status)
        @test st_bad.step[] == 0
        @test badmass.x[1] == x_bad0
        @test all(badmass.v[c] == v_bad0[c] for c = 1:3)
        @test all(st_bad.Ep[c] == Ep_bad0[c] for c = 1:3)
        @test all(st_bad.Bp[c] == Bp_bad0[c] for c = 1:3)

        # An invalid density floor is rejected before the moment fields change.
        f = HybridFields{1,Float64}((8,))
        fill!(f.n, 1.0)
        for c = 1:3
            fill!(f.ui[c], c + 1.0)
        end
        empty = ParticleSet{1,Float64}(0)
        @test_throws ArgumentError mpi_compute_moments!(
            f,
            empty,
            g,
            NGP(),
            0.0,
            ctx;
            gpu_status = status,
        )
        @test all(==(1.0), f.n)
        @test all(all(==(c + 1.0), f.ui[c]) for c = 1:3)
    finally
        free_mpi_communicator!(ctx)
    end
end

@testset "GPU-aware MPI status and host staging fallback" begin
    ensure_mpi_initialized!()
    status = gpu_aware_mpi_status()
    @test status isa GPUAwareMPIStatus
    @test status.enabled == (status.cuda || status.rocm)
    @test status.source === :mpi
    @test occursin("cuda=", status.reason)
    @test occursin("rocm=", status.reason)

    withenv("JULIA_MPI_HAS_CUDA" => "true", "JULIA_MPI_HAS_ROCM" => "false") do
        forced = gpu_aware_mpi_status(; initialize = false)
        @test forced.enabled
        @test forced.cuda
        @test !forced.rocm
    end

    host = [1.0, 2.0, 3.0]
    @test !mpi_buffer_uses_host_staging(host; status)
    @test host_staging_buffer(host) === host

    capable = GPUAwareMPIStatus(true, true, true, :test, "transport flags only")
    matrix = reshape(collect(1:12), 3, 4)
    columns = view(matrix, 1:2, :)
    staged = prepare_mpi_buffer(columns; status = capable, intent = :inplace)
    @test staged.used_host_staging && staged.buffer == columns
    staged.buffer .*= -1
    finish_mpi_buffer!(staged)
    @test matrix == [-1 -4 -7 -10; -2 -5 -8 -11; 3 6 9 12]

    wrapped = WrappedMPIArray(copy(host))
    @test mpi_buffer_uses_host_staging(wrapped; status)

    send_plan = prepare_mpi_buffer(wrapped; status, intent = :send)
    @test send_plan.used_host_staging
    @test !send_plan.copy_back
    @test send_plan.buffer == host
    send_plan.buffer[1] = 9.0
    finish_mpi_buffer!(send_plan)
    @test wrapped[1] == 1.0

    recv_plan = prepare_mpi_buffer(wrapped; status, intent = :recv)
    @test recv_plan.used_host_staging
    @test recv_plan.copy_back
    recv_plan.buffer .= [4.0, 5.0, 6.0]
    @test finish_mpi_buffer!(recv_plan) === wrapped
    @test collect(wrapped) == [4.0, 5.0, 6.0]

    @test_throws ArgumentError prepare_mpi_buffer(wrapped; status, intent = :bad)
    @test_throws DimensionMismatch copy_from_host_staging!(wrapped, ones(2))
end

@testset "one-rank MPI diagnostics agree with serial reference" begin
    ensure_mpi_initialized!()
    layout = LogicalRankLayout((1,); periodic = (true,))
    ctx = create_cartesian_communicator(layout; comm = MPI.COMM_SELF)
    try
        local_value = (energy = [1.0, 2.0, 3.0], extrema = (lo = -2.0, hi = 5.0), count = 4)
        for op in (:sum, :min, :max)
            @test mpi_allreduce_diagnostics(local_value, ctx; op) ==
                  reduce_diagnostics([local_value]; op)
        end
        @test_throws ArgumentError mpi_allreduce_diagnostics("bad leaf", ctx; op = :sum)
        @test_throws ArgumentError mpi_allreduce_diagnostics(1.0, ctx; op = :prod)
        @test_throws ArgumentError mpi_allreduce_diagnostics(["bad"], ctx)
        @test_throws ArgumentError mpi_allreduce_diagnostics(big(1), ctx)
        flags = mpi_allreduce_diagnostics((true, trues(2)), ctx)
        @test flags[1] === 1 && flags[2] isa Vector{Int} && flags[2] == [1, 1]

        reduced = mpi_allreduce_diagnostics((field = WrappedMPIArray([2.0, 3.0]),), ctx; op = :sum)
        @test reduced.field isa Vector{Float64}
        @test reduced.field == [2.0, 3.0]
    finally
        free_mpi_communicator!(ctx)
    end
end

@testset "mpi_step! validates timestep and subcycles before mutation" begin
    ensure_mpi_initialized!()
    g = FourierGrid((4,), (2π,))
    layout = LogicalRankLayout((1,); periodic = (true,))
    ctx = create_cartesian_communicator(layout; comm = MPI.COMM_SELF)
    try
        ps = ParticleSet{1,Float64}(4)
        load_lattice_1d!(ps, 0.0, 2π)
        set_density_weight!(ps, 1.0, g)
        st = HybridStepper(g, HybridModel(IsothermalElectrons(0.0)), NGP(), nparticles(ps))
        fill!(st.fields.B[3], 1.0)
        init!(st, ps)
        status = gpu_aware_mpi_status()

        x0 = copy(ps.x[1])
        v0 = ntuple(c -> copy(ps.v[c]), 3)
        B0 = ntuple(c -> copy(st.fields.B[c]), 3)
        time0, step0, work_len0 = st.time[], st.step[], length(st.work)

        @test_throws ArgumentError mpi_step!(st, ps, ctx, 0.1; NB = 0, gpu_status = status)
        @test_throws ArgumentError mpi_step!(st, ps, ctx, NaN; NB = 1, gpu_status = status)
        @test_throws ArgumentError mpi_step!(st, ps, ctx, -0.1; NB = 1, gpu_status = status)
        @test (st.time[], st.step[], length(st.work)) == (time0, step0, work_len0)
        @test ps.x[1] == x0
        @test all(ps.v[c] == v0[c] for c = 1:3)
        @test all(st.fields.B[c] == B0[c] for c = 1:3)
    finally
        free_mpi_communicator!(ctx)
    end
end
