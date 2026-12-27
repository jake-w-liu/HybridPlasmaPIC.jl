using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() || error("Physical NVIDIA hardware required")
CUDA.allowscalar(false)
println("Julia ", VERSION, " CUDA ", Base.pkgversion(CUDA), " GPU ", CUDA.name(CUDA.device()))
function model(x, schema)
    p = ParticleSet{1,Float64}(1; q = -1.0, m = 1.0)
    p.x[1][1] = x
    p.weight[1] = 1.0
    dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
    gpu = ParticleSet{1,Float64}(
        map(dev, p.x),
        map(dev, p.v),
        dev(p.weight),
        dev(p.id),
        dev(p.tag),
        p.q,
        p.m,
    )
    implicit = schema > 4 ? (atol = 1e-13, rtol = 1e-13, max_iterations = 64) : nothing
    subcycles = mod1(schema, 4) > 2 ? 2 : 1
    return cuda_yee_pec_em_stepper(
        (4,),
        (1.2,),
        gpu;
        dt = 0.125,
        left_electric = 1.0,
        implicit,
        relativistic = iseven(schema),
        subcycles,
    )
end
snap(st) = cuda_yee_em_host_snapshot(st)
function check(mode)
    @testset "PEC $mode" begin
        for schema = 1:8
            for (case, x) in ((:tie, 3 * 0.3), (:off, 0.875), (:right, 0.9))
                src = model(x, schema)
                dst = model(x / 2, schema)
                for k = 0:1
                    k > 0 && step!(src)
                    a = snap(src)
                    @test a.schema == schema
                    raw = joinpath(root, "old$(schema)_$(case)_$(k)")
                    arc = raw * "_arc"
                    if mode === :write
                        save_checkpoint(raw, src)
                        archive_run(arc, src; rng_seed = 19)
                        if case === :tie
                            @test only(a.species[1].x[1]) == x
                        end
                    else
                        for (read!, file) in ((load_checkpoint!, raw), (load_archive!, arc))
                            before = snap(dst)
                            if case === :tie && k > 0
                                @test_throws ArgumentError read!(dst, file)
                                @test isequal(before, snap(dst))
                            else
                                read!(dst, file)
                                @test isequal(snap(dst), a)
                                next = model(x, schema)
                                for _ = 1:k+1
                                    step!(next)
                                end
                                @test isequal(snap(step!(dst)), snap(next))
                            end
                        end
                    end
                end
            end
        end
    end
end
length(ARGS) == 2 && ARGS[1] in ("write", "read") || error("pass write|read DIRECTORY")
const root = abspath(ARGS[2])
if first(ARGS) == "write"
    mkdir(root)
    check(:write)
    exit()
end
check(:read)
flush(stdout)
for (i, file) in enumerate(("cuda_pec_boris", "cuda_pec_origin", "cuda_pec_midpoint"))
    @testset "$file" begin
        Base.include(
            Core.eval(Main, :(module $(Symbol("Check", i)) end)),
            joinpath(pwd(), "test", "device", file * ".jl"),
        )
    end
    flush(stdout)
end
