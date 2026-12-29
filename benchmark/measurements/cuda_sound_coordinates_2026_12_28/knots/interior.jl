using HybridPlasmaPIC, Test, Serialization
import CUDA
@assert VERSION >= v"1.13" && !haskey(ENV, "PMI_RANK")
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
@assert startswith(pathof(HybridPlasmaPIC), joinpath(pwd(), "src"))
const cu = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
device(x::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(x)
device(p::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(device, p.x),
    map(device, p.v),
    device(p.weight),
    device(p.id),
    device(p.tag),
    p.q,
    p.m,
)
snapshot(st) = cuda_hybrid_host_snapshot(st)
function makecase(shape; extra = true)
    n = 8
    p = ParticleSet{1,Float32}(n + extra)
    p.x[1][1:n] .= 0:n-1
    p.id .= eachindex(p.weight)
    if extra
        p.x[1][end] = (shape isa NGP || shape isa TSC) ? 3.5f0 : 3.0f0
        p.v[1][end] = -2.0f0^-57
        p.weight[end] =
            shape isa CIC ? 2.0f0^60 : shape isa TSC ? 2.0f0^121 : shape isa PCS ? 2.0f0^120 : 1.0f0
    end
    return cuda_hybrid_stepper(
        (n,),
        (Float32(n),),
        HybridModel(IsothermalElectrons(0.0f0)),
        device(p);
        dt = 0.125f0,
        shape,
        particle_coordinates = :compensated,
    )
end
@testset "Public hybrid and independent rational controls" begin
    include("images.jl")
    include("cost.jl")
    @testset "Low part at interior shape knots" begin
        for (shape, idx, target) in (
            (NGP(), 4, 1.0f0),
            (CIC(), 3, 2.0f0^30),
            (TSC(), 3, 2.0f0^(-31)),
            (PCS(), 2, Float32(2.0^(-90) / 6)),
        )
            @testset "$shape" begin
                st = init!(makecase(shape))
                init = snapshot(st)
                snap = snapshot(step!(st))
                x = only(snap.species).x[1][end]
                tail = only(snap.offsets)[1][end]
                @show shape x tail init.fields.n snap.fields.n
                @test tail == -2.0^-60
                if !(shape isa PCS)
                    @test snap.fields.n[idx] == 2.0f0
                end
                field = zeros(Float32, 8)
                field[idx] = shape isa NGP ? 1.0f0 : 2.0f0^90
                cu._ch_scope(st) do
                    m = only(st.motion)
                    chart = cu._cx_chart(st, only(st.species).x, m, :accepted)
                    cu._cx_gather!(st, m, chart, st.fields, map(device, (field, field, field)))
                    @show Array(m.Ep[1])[end] target
                    @test all(a -> Array(a)[end] == target, m.Ep)
                end
                mktempdir(only(ARGS)) do dir
                    save_checkpoint(joinpath(dir, "raw"), st)
                    archive_run(joinpath(dir, "archive"), st; rng_seed = 0)
                    result = snapshot(step!(st))
                    for (reader, file) in ((load_checkpoint!, "raw"), (load_archive!, "archive"))
                        dest = init!(makecase(shape; extra = false))
                        reader(dest, joinpath(dir, file))
                        @test isequal(snapshot(dest), snap)
                        @test isequal(snapshot(step!(dest)), result)
                    end
                end
            end
        end
    end

end
