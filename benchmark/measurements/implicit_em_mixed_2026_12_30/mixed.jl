# Use python -B mixed.py for one or two substeps, or python -B fine_case.py
# for four or eight. Run Julia >=1.13 with OPENBLAS_NUM_THREADS=1:
# --threads=1,0 mixed.jl cpu|mpi|cuda [0:3] [0|1|2|4|8|fine]
# The final argument 0 selects one and two. The word fine selects four and eight.
module MixedImplicitTrajectory
using HybridPlasmaPIC, Test, LinearAlgebra

@assert VERSION >= v"1.13" && Threads.nthreads() == BLAS.get_num_threads() == 1
@assert 1 <= length(ARGS) <= 3 && ARGS[1] in ("cpu", "mpi", "cuda")
const DEVICE, PENCILS = ARGS[1] == "cuda", ARGS[1] == "mpi"
const SHAPE = parse(Int, get(ARGS, 2, "0"))
const MODE = get(ARGS, 3, "0")
const FINE = MODE in ("4", "8", "fine")
const SPLIT = MODE == "fine" ? 0 : parse(Int, MODE)
@assert SHAPE in 0:3 && SPLIT in (0, 1, 2, 4, 8)
const N, BOX = (3, 5, 5), (1.5, 3.75, 5.0)
const NC, DT = prod(N), (3 / 16, 1 / 8, 1 / 4)
const ATOL = DEVICE ? 64eps() : 1e-12
const LIMIT = 128 * ATOL
if PENCILS
    import MPI, PencilArrays, PencilFFTs
    ensure_mpi_initialized!()
    const COMM = MPI.COMM_WORLD
    const RANK, RANKS = Int(MPI.Comm_rank(COMM)), Int(MPI.Comm_size(COMM))
    @assert RANKS in (2, 4, 8)
    total(a) = MPI.Allreduce(a, +, COMM)
    barrier() = MPI.Barrier(COMM)
    folder() = MPI.bcast(RANK == 0 ? mktempdir() : "", 0, COMM)
    function globalfield(a)
        cells = PencilArrays.global_view(a)
        f = zeros(N)
        for I in CartesianIndices(cells)
            f[I] = cells[I]
        end
        total(f)
    end
    function seed!(a, x)
        cells = PencilArrays.global_view(a)
        for I in CartesianIndices(cells)
            cells[I] = x[I]
        end
    end
else
    @assert !any(m.Initialized() for (k, m) in Base.loaded_modules if k.name == "MPI")
    const RANK, RANKS = 0, 1
    total(a) = a
    barrier() = nothing
    folder() = mktempdir()
    globalfield(a) = a
    seed!(a, x) = copyto!(a, x)
end
if DEVICE
    import CUDA
    CUDA.functional() && CUDA.cuFFT.functional() || error("Physical CUDA and cuFFT required")
    CUDA.allowscalar(false)
    @show CUDA.name(CUDA.device()) pkgversion(CUDA)
    device(a::Array{T,D}) where {D,T} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
    device(p::ParticleSet{3,T}) where {T} = ParticleSet{3,T}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
end

readarray(io, dims...) = read!(io, zeros(dims...))
function headers(io)
    x, v = readarray(io, 12, 3), readarray(io, 12, 3)
    w, q, m = ntuple(_ -> readarray(io, 12), 3)
    e, b = ntuple(_ -> ntuple(_ -> readarray(io, N...), 3), 2)
    (; x, v, w, q, m, e, b)
end
function reference(io)
    x, v = readarray(io, 12, 3), readarray(io, 12, 3)
    e, b = readarray(io, NC, 3), readarray(io, NC, 3)
    rho, prior = readarray(io, NC), readarray(io, NC)
    raw, j = readarray(io, NC, 3), readarray(io, NC, 3)
    work = readarray(io, 5)
    (; x, v, e, b, rho, prior, raw, j, work)
end

function setup(input, order, count)
    shape = (CIC(), TSC(), PCS())[order]
    # Initially give every particle to rank zero. Initialization must migrate
    # the anchor cells. Two mobile rows then cross all three periodic seams.
    rows = map(1:3) do s
        lo = 4 * (s - 1)
        p = ParticleSet{3,Float64}(RANK == 0 ? 4 : 0; q = input.q[lo+1], m = input.m[lo+1])
        for i in eachindex(p.weight)
            id = lo + i
            for d = 1:3
                p.x[d][i] = input.x[id, d]
                p.v[d][i] = input.v[id, d]
            end
            p.id[i], p.weight[i], p.tag[i] = id, input.w[id], 20 + id
        end
        p
    end
    opts = (; mobile = [true, false, true], c = 2.0, nonlinear_atol = ATOL)
    if DEVICE
        st = cuda_implicit_empic(
            N,
            BOX,
            map(device, rows);
            dt = first(DT),
            variable_dt = true,
            shape,
            n_sub = count,
            E = map(device, input.e),
            B = map(device, input.b),
            opts...,
        )
        return init!(st)
    end
    params = (; opts..., nonlinear_rtol = 0.0, memory = 5)
    if PENCILS
        grid = distributed_fourier_grid(N, BOX; process_grid = (2, RANKS ÷ 2))
        st = distributed_implicit_empic(grid, rows; shape, n_sub = count, params...)
    else
        st = ImplicitEMPICStepper(FourierGrid(N, BOX), shape, rows; params...)
    end
    foreach(seed!, st.fields.E, input.e)
    foreach(seed!, st.fields.B, input.b)
    init!(st, rows)
end
advance(st, h) = DEVICE ? step!(st; dt = h) : step!(st, st.owners, h)

function restart(st, other, path)
    if DEVICE
        save_checkpoint(path, st)
        load_checkpoint!(other, path)
    elseif PENCILS
        save_mpi_checkpoint(path, st)
        load_mpi_checkpoint!(other, path)
    else
        save_checkpoint(path, st, st.owners)
        load_checkpoint!(other, other.owners, path)
    end
    other
end
function history(st)
    DEVICE && return cuda_implicit_em_host_snapshot(st)
    f, r = st.fields, st.last_report
    (
        map(parent, (f.E..., f.B..., f.Jraw..., f.J..., f.rho_n, f.rho_np1)),
        map(p -> (p.x, p.v, p.weight, p.tag, p.id, p.q, p.m), st.owners),
        st.time[],
        st.step[],
        st.last_dt[],
        ntuple(i -> getfield(r, i), fieldcount(typeof(r))),
    )
end

function readout(st, t, step, interval, h)
    if DEVICE
        a = history(st)
        r = cuda_implicit_em_host_diagnostics(st).latest
        @test a.time === t && a.step == step && a.interval.dt === interval
        @test max(r.ampere, r.faraday, r.velocity) <= ATOL
        @test max(r.continuity, r.gauss, r.magnetic_divergence) <= 256eps()
        return a.fields, a.species, a.offsets, a.fields.rho, a.opening.fields.rho, r.work
    end
    d = implicit_em_diagnostics(st, st.owners)
    r = d.last_report
    @test st.time[] === t && st.step[] == step && st.last_dt[] === interval && r.dt === h
    @test max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <= ATOL
    @test max(r.continuity, r.gauss, r.magnetic_divergence) <= 256eps()
    @test d.particle_charge == 0 && sum(r.defects) == r.energy_change
    w = (r.delta_kinetic, r.particle_work, r.raw_work, r.current_work, r.delta_field)
    return st.fields, st.owners, nothing, st.fields.rho_np1, st.fields.rho_n, w
end

function divergence(f)
    # Differentiate the finite Fourier series directly at each node.
    out = zeros(N)
    for I in CartesianIndices(N), d = 1:3, j = 1:N[d]
        J = CartesianIndex(Base.setindex(Tuple(I), j, d))
        for k = 1:(N[d]÷2)
            factor = -4π * k / (BOX[d] * N[d]) * sinpi(2k * (I[d] - j) / N[d])
            out[I] += factor * f[LinearIndices(N)[J], d]
        end
    end
    vec(out)
end
peak(x) = maximum(abs, x)
function compare(st, input, ref, t, step, interval, h)
    f, species, offsets, r1, r0, work = readout(st, t, step, interval, h)
    e, b, raw, j = map(x -> hcat(map(a -> vec(globalfield(a)), x)...), (f.E, f.B, f.Jraw, f.J))
    rho, prior = vec(globalfield(r1)), vec(globalfield(r0))
    @test max(
        peak(divergence(e) - rho),
        peak(divergence(b)),
        peak(rho - prior + h * divergence(j)),
    ) <= 256eps()
    rawgap = peak(rho - prior + h * divergence(raw))
    @test rawgap > 1e-6
    x, v, ids = zeros(12, 3), zeros(12, 3), zeros(Int, 12)
    for (s, p) in enumerate(species), i in eachindex(p.weight)
        id = Int(p.id[i])
        @test 4(s - 1) < id <= 4s && p.tag[i] == 20 + id && p.weight[i] === input.w[id]
        ids[id] += 1
        for d = 1:3
            x[id, d] = p.x[d][i] + (DEVICE ? offsets[s][d][i] : 0.0)
            v[id, d] = p.v[d][i]
        end
    end
    @test all(==(1), total(ids))
    x, v = total(x), total(v)
    @test x[5:8, :] == input.x[5:8, :] && all(iszero, v[5:8, :])
    err = maximum((
        peak(x - ref.x),
        peak(v - ref.v),
        peak(e - ref.e),
        peak(b - ref.b),
        peak(rho - ref.rho),
        peak(prior - ref.prior),
        peak(raw - ref.raw),
        peak(j - ref.j),
    ))
    @test err <= LIMIT
    w = Float64.(collect(work))
    werr = peak(w - ref.work)
    @test werr <= LIMIT
    projection = w[3] - w[4]
    @test sign(projection) == sign(ref.work[3] - ref.work[4]) && abs(projection) > 1e-10
    return (; err, werr, rawgap, projection)
end
owner(st) = PENCILS ? total(1 in st.owners[1].id ? RANK + 1 : 0) : 1
function run(input, order, count, refs, dir)
    st = setup(input, order, count)
    initial = owner(st)
    other = nothing
    t = 0.0
    for (i, dt) in enumerate(DT)
        h = dt / count
        calls = DEVICE || PENCILS ? 1 : count
        for n = 1:calls
            span = dt / calls
            advance(st, span)
            if other !== nothing
                advance(other, span)
                @test isequal(history(st), history(other))
            end
            t += span
            idx = (i - 1) * count + n * (count ÷ calls)
            result = compare(st, input, refs[idx], t, (i - 1) * calls + n, span, h)
            if RANK == 0
                println((; order, count, idx, t, result...))
                flush(stdout)
            end
        end
        if i == 2
            path = joinpath(dir, "checkpoint-$order-$count")
            other = restart(st, setup(input, order, count), path)
            @test isequal(history(other), history(st))
        end
    end
    if PENCILS
        @test owner(st) != initial
    end
end
@testset "Three-axis moving charges and nonlinear Lorentz force" begin
    dir = folder()
    RANK == 0 &&
        println((; VERSION, source = pathof(HybridPlasmaPIC), RANKS, N, BOX, DT, ATOL, LIMIT))
    open(joinpath(@__DIR__, FINE ? "mixed_fine.bin" : "mixed.bin"), "r") do io
        input = headers(io)
        for order = 1:3, count in (FINE ? (4, 8) : (1, 2))
            refs = [reference(io) for _ = 1:length(DT)*count]
            SHAPE in (0, order) && SPLIT in (0, count) || continue
            @testset "order $order common substeps $count" begin
                run(input, order, count, refs, dir)
            end
        end
        @test eof(io)
    end
    barrier()
end
end
