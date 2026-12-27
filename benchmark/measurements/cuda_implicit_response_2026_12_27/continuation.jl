# Run in separate Julia processes using both physical CUDA environments.
using HybridPlasmaPIC, Serialization, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("physical GPU required")
CUDA.allowscalar(false)
include(joinpath(@__DIR__, "../../../test/device/support/cuda_implicit_yee_em.jl"))
function build(path, proper, nodal, variable, response, empty)
    input = path == 2 ? winding_sample() : path == 1 && !proper ? fast_case() : signed_case()
    people = empty ? [ParticleSet{1,Float64}(0; q = p.q, m = p.m) for p in input] : input
    kwargs = response ? (; response_frequency = 0.875) : (;)
    return cuda_implicit_yee_em_stepper(
        (N,),
        (L,),
        map(resident, people);
        dt = H,
        c = path == 2 && proper ? 96.0 : C,
        E = map(device, E0),
        B = map(device, B0),
        mean_electric_x = 1 / 8,
        background_charge = nodal ? device([1 / 32; -1 / 32; zeros(N - 2)]) : 0.0,
        rtol = 1e-12,
        max_crossings = path == 1 ? N : 0,
        max_periods = path == 2 ? 4 : 1,
        kinematics = proper ? :relativistic : :nonrelativistic,
        variable_dt = variable,
        kwargs...,
    )
end

state(st) = (; snapshot(st)..., runtime = nothing)
function check(action, dir, path, proper, nodal, variable, response)
    schema =
        1 +
        Int(variable) +
        2Int(path > 0) +
        4Int(proper) +
        8Int(nodal) +
        16Int(path == 2) +
        32Int(response)
    base = joinpath(dir, string(schema))
    raw, arc = base * ".jls", base * ".arc"
    h = variable ? H / 2 : H
    if action == "write"
        st = init!(build(path, proper, nodal, variable, response, false))
        step!(st)
        step!(st; dt = h)
        saved = state(st)
        @test saved.schema == schema
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = schema)
        serialize(base, (saved, state(step!(st))))
    else
        saved, expected = deserialize(base)
        for (restore!, file) in ((load_checkpoint!, raw), (load_archive!, arc))
            st = build(path, proper, nodal, variable, response, true)
            restore!(st, file)
            @test isequal(state(st), saved)
            @test isequal(state(step!(st)), expected)
        end
    end
    println((; action, schema, path, proper, nodal, variable, response))
    flush(stdout)
end

action, version, dir = ARGS
action in ("write", "read") || error("expected write or read")
version in ("original", "response") || error("expected original or response")
println((; julia = VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device())))
mkpath(dir)
@testset "Separate-process CUDA implicit continuation" begin
    for path = 0:2, proper in (false, true), nodal in (false, true), variable in (false, true)
        check(action, dir, path, proper, nodal, variable, version == "response")
    end
end
