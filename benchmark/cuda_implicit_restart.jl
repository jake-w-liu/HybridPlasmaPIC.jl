# Use independent project trees and the same directory in two Julia processes.
# julia --startup-file=no --project=... benchmark/cuda_implicit_restart.jl write DIR
# julia --startup-file=no --project=... benchmark/cuda_implicit_restart.jl read DIR
using HybridPlasmaPIC, Test, Serialization
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("physical NVIDIA hardware required")
CUDA.allowscalar(false)
include("../test/device/support/cuda_implicit_yee_em.jl")

length(ARGS) == 2 && ARGS[1] in ("write", "read") ||
    error("expected write or read, then a directory")
mode, root = ARGS
function continuation(mode, root, variable, long, proper; turns = false, nodal = false)
    options = (; variable_dt = variable, max_crossings = long ? 5 : 0)
    proper && (options = (; options..., kinematics = :relativistic))
    schedule = variable ? (H, H / 3, H / 2) : (H, H, H)
    case = turns ? winding_sample : long ? fast_case : signed_case
    build(ps) = turns ? winding_model(ps; variable, proper, nodal) : coupled(ps; options...)
    println((; source = pathof(HybridPlasmaPIC), julia = VERSION, cuda = Base.pkgversion(CUDA)))
    if mode == "write"
        ispath(root) && error("write to a new directory")
        mkpath(root)
        st = init!(build(case()))
        for i = 0:2
            path = joinpath(root, string(i))
            serialize(path * ".host", snapshot(st))
            save_checkpoint(path, st)
            archive_run(path * ".archive", st; rng_seed = 17)
            step!(st; dt = schedule[i+1])
            println((;
                i,
                time = st.time,
                latest = cuda_implicit_yee_em_host_diagnostics(st).latest,
            ))
        end
        serialize(joinpath(root, "3.host"), snapshot(st))
    else
        @testset "Cross-process implicit Yee continuation" for i = 0:2
            path = joinpath(root, string(i))
            saved = deserialize(path * ".host")
            continued = deserialize(joinpath(root, string(i + 1) * ".host"))
            @test saved.step == i
            @test saved.schema ===
                  (variable ? 2 : 1) +
                  (long ? 2 : 0) +
                  (proper ? 4 : 0) +
                  16Int(turns) +
                  8Int(nodal)
            for (reader, file) in ((load_checkpoint!, path), (load_archive!, path * ".archive"))
                people = [ParticleSet{1,Float64}(0; q = ps.q, m = ps.m) for ps in signed_case()]
                st = build(people)
                @test reader(st, file) === st
                actual = snapshot(st)
                @test isequal((; actual..., runtime = saved.runtime), saved)
                next = snapshot(step!(st; dt = schedule[i+1]))
                @test isequal((; next..., runtime = continued.runtime), continued)
                @test actual.runtime.cuda == string(Base.pkgversion(CUDA))
                println((;
                    i,
                    reader = string(reader),
                    from = saved.runtime.cuda,
                    to = actual.runtime.cuda,
                    gauss = next.latest.gauss,
                    continuity = next.latest.continuity,
                ))
            end
        end
    end
end

if get(ENV, "HPIC_CUDA_IMPLICIT_TURNS", "") == "1"
    for variable in (false, true), proper in (false, true), nodal in (false, true)
        schema = 19 + Int(variable) + 4Int(proper) + 8Int(nodal)
        println((; schema, variable, proper, nodal))
        continuation(
            mode,
            joinpath(root, string(schema)),
            variable,
            true,
            proper;
            turns = true,
            nodal,
        )
    end
elseif get(ENV, "HPIC_CUDA_IMPLICIT_ALL", "") == "1"
    for variable in (false, true), long in (false, true), proper in (false, true)
        schema = 1 + Int(variable) + 2Int(long) + 4Int(proper)
        println((; schema, variable, long, proper))
        continuation(mode, joinpath(root, string(schema)), variable, long, proper)
    end
else
    variable = get(ENV, "HPIC_CUDA_IMPLICIT_VARIABLE", "") == "1"
    long = get(ENV, "HPIC_CUDA_IMPLICIT_MULTICELL", "") == "1"
    proper = get(ENV, "HPIC_CUDA_IMPLICIT_PROPER", "") == "1"
    continuation(mode, root, variable, long, proper)
end
