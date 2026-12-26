using HybridPlasmaPIC, Test, Serialization
import CUDA

CUDA.functional() || error("The PEC restart suite requires an NVIDIA GPU")
CUDA.allowscalar(false)

function cavity(schema, left)
    p = ParticleSet{1,Float64}(1; q = 1, m = 1)
    p.x[1][1], p.v[1][1], p.weight[1] = 0.25, 0.1, 0.25
    dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
    ps = ParticleSet{1,Float64}(
        map(dev, p.x),
        map(dev, p.v),
        dev(p.weight),
        dev(p.id),
        dev(p.tag),
        p.q,
        p.m,
    )
    controls = (atol = 1e-13, rtol = 1e-13, max_iterations = 64)
    return cuda_yee_pec_em_stepper(
        (8,),
        (8.0,),
        ps;
        dt = 0.125,
        left_electric = left,
        relativistic = iseven(schema),
        subcycles = schema in (3, 4, 7, 8) ? 2 : 1,
        implicit = schema > 4 ? controls : nothing,
    )
end

@testset "The initial PEC trace binds the first opening, schema $schema" for schema = 1:8
    snapshot = cuda_yee_em_host_snapshot
    state = cavity(schema, 0.25)
    saved = snapshot(step!(state))
    @test saved.schema == schema
    @test saved.previous_fields.E[1][1] == 0.25
    @test saved.fields.E[1][1] != 0.25
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
        save_checkpoint(raw, state)
        archive_run(arc, state; rng_seed = 12)
        expected = snapshot(step!(state))
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            dest = cavity(schema, 0.25)
            restore!(dest, path)
            @test isequal(snapshot(dest), saved)
            @test isequal(snapshot(step!(dest)), expected)
        end

        # Change only the configured initial trace. The saved trajectory
        # still satisfies Ampere and the charge equations on every node.
        bad = (; saved..., configuration = (; saved.configuration..., left_electric = 0.0))
        serialize(raw, bad)
        save_run(arc, bad, load_run(arc).meta)
        other = cavity(schema, 0.0)
        before = snapshot(other)
        @test before.configuration == bad.configuration
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            @test_throws "initial Gauss field" restore!(other, path)
            @test isequal(snapshot(other), before)
        end
    end
end
