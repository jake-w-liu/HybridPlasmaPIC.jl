using Test, CUDA, HybridPlasmaPIC, LinearAlgebra, Statistics
BLAS.set_num_threads(1)
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
device(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function build(T, n)
    D = length(n)
    rows = 4prod(n)
    p = ParticleSet{D,T}(rows)
    p.weight .= T(1 / 4)
    inds = CartesianIndices(n)
    for i = 1:rows, j = 1:D
        p.x[j][i] = inds[mod1(i, prod(n))][j] - 1
    end
    p.v[2] .= T(1 / 8)
    ions = ParticleSet{D,T}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
    B = map(device, (zeros(T, n), ones(T, n), zeros(T, n)))
    m = HybridModel(IsothermalElectrons(T(1 / 4)))
    st = cuda_camcl_stepper(
        n,
        T.(n),
        m,
        [ions];
        B,
        dt = T(1 / 32),
        NB = 2,
        shape = CIC(),
        cartesian = true,
    )
    init_camcl!(st)
end
function trace_step(st)
    result = CUDA.@profile external = false step!(st)
    trace = result.device
    transfers = Dict{Tuple{String,Int},Int}()
    copies, kernels = 0.0, 0.0
    for i in eachindex(trace.name)
        name = strip(trace.name[i])
        dt = trace.stop[i] - trace.start[i]
        if startswith(name, "[copy ")
            key = (String(name), Int(trace.size[i]))
            transfers[key] = get(transfers, key, 0) + 1
            copies += dt
        elseif !startswith(name, "[")
            kernels += dt
        end
    end
    !isempty(transfers) && kernels > 0 || error("incomplete CUPTI trace")
    @assert all(
        bytes <= 24 || occursin("device to device", kind) for (kind, bytes) in keys(transfers)
    )
    return (; transfers = sort!(collect(transfers); by = first), copies, kernels)
end


function runbatch(st)
    for _ = 1:5
        step!(st)
    end
    CUDA.synchronize()
    nothing
end
function check(st, T, n)
    s = cuda_camcl_host_snapshot(st)
    @test s.receipt.bootstrap === :persistent
    @test iszero(s.receipt.drift)
    @test s.core.fields.B == (zeros(T, n), ones(T, n), zeros(T, n))
    @test all(a -> all(iszero, a), s.core.fields.E)
    @test all(isone, s.core.fields.n)
    ions = only(st.species)
    @test all(==(T(1 / 8)), Array(ions.v[2]))
    @test all(iszero, Array(ions.v[1])) && all(iszero, Array(ions.v[3]))
    inds = CartesianIndices(n)
    for j in eachindex(n)
        x = Array(ions.x[j])
        @test all(
            i -> x[i] == mod(inds[mod1(i, prod(n))][j] - 1 + (j == 2 ? s.core.time / 8 : 0), n[j]),
            eachindex(x),
        )
    end
    s.core.step
end
function series(T, n)
    st = build(T, n)
    arrays = X._cx_storage(st.core, st.species; extra = X._ccx_extra(st))
    managed = sum(sizeof, arrays)
    runbatch(st)
    before = check(st, T, n)
    traced = trace_step(st)
    GC.gc(true)
    rows = map(1:9) do _
        r = CUDA.@timed runbatch(st)
        (r.time / 5, r.cpu_bytes / 5, r.gpu_bytes / 5)
    end
    after = check(st, T, n)
    @test after == before + 46
    med = ntuple(j -> median(x[j] for x in rows), 3)
    println((; T, n, rows, med, managed, arrays = length(arrays), traced))
    flush(stdout)
    nothing
end
@testset "Constant parallel flow and resident step measurements" begin
    for (T, n) in (
        (Float64, (32, 32)),
        (Float32, (16, 16, 16)),
        (Float64, (16, 16, 16)),
        (Float32, (32, 32, 32)),
    )
        series(T, n)
        GC.gc(true)
        CUDA.reclaim()
    end
end
