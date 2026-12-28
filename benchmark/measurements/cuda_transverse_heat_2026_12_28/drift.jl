function driftgrid(T; cgl = false, count = 128)
    n = (4, 4, 4)
    ion = ParticleSet{3,T}(count)
    for i = 1:count
        I = CartesianIndices(n)[mod1(i, prod(n))]
        for d = 1:3
            ion.x[d][i] = I[d] - 1 + T(1 / 8)
            ion.v[d][i] = ldexp(i <= prod(n) ? one(T) : -one(T), 61)
        end
        ion.weight[i] = T(1 / 2)
    end
    B = ntuple(_ -> resident(ones(T, n)), 3)
    law =
        cgl ? CGLElectrons(zero(T), zero(T), one(T), one(T)) :
        FieldAlignedConductingElectrons{T}(2; κ_parallel = 0, κ_perpendicular = 3)
    opt = cgl ? (;) : (; heat_operator = :paired_faces)
    st = cuda_hybrid_stepper(
        n,
        T.(n),
        HybridModel(law),
        resident(ion);
        dt = T(1 / 16),
        shape = NGP(),
        B,
        opt...,
    )
    return st
end
@testset "Opposing drifts across many periods" begin
    for T in (Float32, Float64), cgl in (false, true)
        st = init!(driftgrid(T; cgl))
        start = cuda_hybrid_host_snapshot(st)
        @test all(isone, start.fields.n)
        @test all(iszero, start.fields.ui)
        path = "tmp/turn"
        save_checkpoint(path, st)
        bad = deepcopy(start)
        bad.species[1].v[1][1] /= 2
        serialize(path, bad)
        @test_throws "checkpoint initial velocity replay" load_checkpoint!(st, path)
        @test isequal(start, cuda_hybrid_host_snapshot(st))
        advanced = cuda_hybrid_host_snapshot(step!(st))
        @test isequal(advanced.species, start.species)
        @test all(isone, advanced.fields.n)
        @test all(iszero, advanced.fields.ui)
        @test all(iszero, advanced.fields.pe)
        if cgl && T === Float32
            @test all(iszero, only(advanced.gyrotropic.offsets))
        end
        save_checkpoint(path, st)
        fresh = driftgrid(T; cgl, count = 1)
        load_checkpoint!(fresh, path)
        @test isequal(advanced, cuda_hybrid_host_snapshot(fresh))
        later = cuda_hybrid_host_snapshot(step!(fresh; dt = T(1 / 32)))
        @test isequal(later.species, start.species)
        @test all(isone, later.fields.n)
        @test all(iszero, later.fields.ui)
        @show T cgl later.policy later.step maximum(abs, only(later.species).v[1])
        flush(stdout)
    end
end
