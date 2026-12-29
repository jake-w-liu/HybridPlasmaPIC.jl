using HybridPlasmaPIC, Test, LinearAlgebra
import CUDA, MPI
@assert !MPI.Initialized() && !haskey(ENV, "PMI_RANK") && VERSION >= v"1.13"
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
@assert startswith(pathof(HybridPlasmaPIC), joinpath(pwd(), "src"))
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
const cu = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
device(x::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(x)
snapshot(st) = cuda_hybrid_host_snapshot(st)
function create(shape, dims::NTuple{D}, side; moving = false) where {D}
    p = ParticleSet{D,Float32}(prod(dims) + 1)
    p.id .= eachindex(p.weight)
    for (i, k) in enumerate(CartesianIndices(dims)), d = 1:D
        p.x[d][i] = k[d] - 1
    end
    for d = 1:D
        p.x[d][end] = shape isa Union{NGP,TSC} ? 2.5f0 : 2.0f0
        p.v[d][end] = side * (-1)^d * 2.0f0^-57
        moving && fill!(p.v[d], p.v[d][end])
    end
    p.weight[end] =
        shape isa CIC ? 2.0f0^60 : shape isa TSC ? 2.0f0^121 : shape isa PCS ? 2.0f0^120 : 1.0f0
    row = ParticleSet{D,Float32}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
    cuda_hybrid_stepper(
        dims,
        Float32.(dims),
        HybridModel(IsothermalElectrons(0.0f0)),
        row;
        dt = 0.125f0,
        shape,
        particle_coordinates = :compensated,
    )
end

# Each coordinate has moved by ±2^-60. A unit lattice contributes
# one to each cell. The other coordinates sum to unit weight when
# projected onto a single axis. These tails follow from the cardinal
# splines themselves, independently of the kernel's choice of base.
function exercise(shape, dims::NTuple{D}, side, moving) where {D}
    st = init!(create(shape, dims, side; moving))
    saved = snapshot(step!(st))
    for d = 1:D
        s = side * (-1)^d
        @test only(saved.offsets)[d][end] == s * 2.0^-60
        index = if shape isa NGP
            s < 0 ? 3 : 4
        elseif shape isa CIC
            3 + s
        elseif shape isa TSC
            s < 0 ? 2 : 5
        else
            3 + 2s
        end
        field = zeros(Float32, dims)
        selectdim(field, d, index) .= shape isa NGP ? 1.0f0 : 2.0f0^90
        expected =
            shape isa NGP ? 1.0f0 :
            shape isa CIC ? 2.0f0^30 : shape isa TSC ? 2.0f0^-31 : Float32(2.0^-90 / 6)
        cu._ch_scope(st) do
            m = only(st.motion)
            chart = cu._cx_chart(st, only(st.species).x, m, :accepted)
            cu._cx_gather!(st, m, chart, st.fields, map(device, (field, field, field)))
            @test all(a -> Array(a)[end] == expected, m.Ep)
        end
        if !(shape isa PCS)
            plane = selectdim(saved.fields.n, d, index)
            @test sum(Float64, plane) == length(plane) + 1
        end
    end
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 0)
        nxt = snapshot(step!(st))
        for (reader, file) in ((load_checkpoint!, raw), (load_archive!, arc))
            copy = init!(create(shape, dims, -side; moving))
            reader(copy, file)
            @test isequal(snapshot(copy), saved)
            @test isequal(snapshot(step!(copy)), nxt)
        end
    end
    println((; shape, dims, side, peak = Sys.maxrss()))
    flush(stdout)
end
@testset "Simultaneous displacements on all axes" begin
    for shape in (NGP(), CIC(), TSC(), PCS()), dims in ((6, 7), (6, 7, 8)), side in (-1, 1)
        @testset "$shape $dims $side" begin
            # At the midpoint the far corner receives a nonzero moment
            # below the binary32 range when the other particles are still.
            if shape isa Union{TSC,PCS} || (shape isa CIC && length(dims) == 3)
                st = init!(create(shape, dims, side))
                state = snapshot(st)
                @test_throws "moments rejected category 5" step!(st)
                @test isequal(snapshot(st), state)
            else
                exercise(shape, dims, side, false)
            end
            # A co-moving uniform lattice keeps even the weakest cell
            # moment in range without changing the spline tail.
            exercise(shape, dims, side, true)
        end
    end
end
