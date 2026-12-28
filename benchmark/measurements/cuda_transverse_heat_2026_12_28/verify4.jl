include("warm.jl")
const package_path = dirname(dirname(pathof(HybridPlasmaPIC)))
const testpath = joinpath(package_path, "test", "device")
function local_group(file, firstword, nextword)
    contents = read(joinpath(testpath, file), String)
    firsti = first(findfirst(firstword, contents))
    lasti = first(findnext(nextword, contents, firsti)) - 1
    return contents[firsti:lasti]
end
const cartfile = "cuda_cartesian.jl"
const facefile = "cuda_cartesian_faces.jl"
module Facing
using HybridPlasmaPIC, Test, Serialization
import CUDA
const cu = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
import Main: resident, local_group, facefile
include_string(
    @__MODULE__,
    local_group(facefile, "function ions", "@testset \"One-sided gradient"),
    "helpers",
)
include_string(
    @__MODULE__,
    local_group(
        facefile,
        "# At the origin the two sine profiles",
        "@testset \"Paired differences at",
    ),
    "face",
)
end
flush(stdout)
@testset "Difference in represented endpoints" begin
    found = 0
    n = (4, 4, 4)
    ion = ParticleSet{3,Float64}(prod(n))
    for i = 1:prod(n), d = 1:3
        ion.x[d][i] = CartesianIndices(n)[i][d] - 1
        ion.v[d][i] = 1 / 4
    end
    B = map(x -> resident(fill(Float64(x), n)), (1.11, 1.4142135623730951, 0.95))
    law = FieldAlignedConductingElectrons{Float64}(2; κ_parallel = 0, κ_perpendicular = 3)
    for sample in (20,)
        p = [
            1 + mod(13i + 11j + 5k + sample * (7i + 3j + k)^2, 97) / 29 for i = 1:4, j = 1:4,
            k = 1:4
        ]
        st = init!(
            cuda_hybrid_stepper(
                n,
                Float64.(n),
                HybridModel(law),
                resident(ion);
                dt = 1 / 16,
                shape = NGP(),
                B,
                pe = resident(p),
                heat_operator = :paired_faces,
            ),
        )
        s = cuda_hybrid_host_snapshot(step!(st))
        old = cu._ch_scope(st) do
            f = st.candidate
            cu._cx_evolve_pressure!(st, f.B, f.pe, st.fields.opening, st.last_dt, 2)
            (pe = Array(f.pe), B = map(Array, f.B))
        end
        if old.pe != s.fields.pe || old.B != s.fields.B
            found += 1
            @show sample maximum(abs, old.pe - s.fields.pe) count(old.pe .!= s.fields.pe) map(
                (x, y) -> maximum(abs, x - y),
                old.B,
                s.fields.B,
            ) map((x, y) -> count(x .!= y), old.B, s.fields.B)
            serialize("tmp/wrong-policy", (; s..., policy = 2))
            @test_throws "pressure replay" load_checkpoint!(st, "tmp/wrong-policy")
            @test isequal(s, cuda_hybrid_host_snapshot(st))
            break
        end
    end
    @test found == 1
end
flush(stdout)
@testset "Alias, stream and transfer" begin
    for T in (Float32, Float64)
        caller = CUDA.stream()
        ctx = CUDA.context()
        st = init!(face(T; flow = true))
        before = cuda_hybrid_host_snapshot(st)
        ps = only(st.species)
        saved = ps.weight
        try
            ps.weight = ps.x[1]
            @test_throws "overlap" init!(st)
        finally
            ps.weight = saved
        end
        @test isequal(before, cuda_hybrid_host_snapshot(st))
        @test CUDA.stream() === caller && CUDA.context() === ctx
        step!(st)
        trace = (CUDA.@profile external = false step!(st)).device
        copies = Dict{Tuple{String,Int},Int}()
        for i in eachindex(trace.name)
            n = strip(trace.name[i])
            startswith(n, "[copy ") || continue
            key = (n, Int(trace.size[i]))
            copies[key] = get(copies, key, 0) + 1
        end
        @show T copies
        @test !isempty(copies)
        external = [
            bytes for ((name, bytes), k) in copies if !occursin("device to device", lowercase(name))
        ]
        @test !isempty(external) && maximum(external) <= 24
        @test CUDA.stream() === caller && CUDA.context() === ctx
    end
end

if pkgversion(CUDA) == v"6.4.1"
    include("drift.jl")
end
