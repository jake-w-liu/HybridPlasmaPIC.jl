using HybridPlasmaPIC, Test, LinearAlgebra, Serialization
BLAS.set_num_threads(1)
@assert VERSION >= v"1.13" && Threads.nthreads() == 1
@show VERSION pathof(HybridPlasmaPIC)
function restore_study(dir)
    mesh = PeriodicShearGrid(FourierGrid((3, 3, 3), (1.0, 3.0, 2.0)); amplitude = 0.25)
    p = ParticleSet{3,Float64}(27)
    load_sheared_uniform!(p, mesh; number_density = 1)
    tracer = ParticleSet{3,Float64}(1)
    tracer.weight[1] = 0
    tracer.x[1][1], tracer.x[2][1], tracer.x[3][1] = 0.25, 0.375, 0.875
    st = init!(ShearedPeriodicHybridPIC(mesh, [p, tracer]; Te = 0, B0 = (0, 0, 0)))
    for _ = 1:8
        step!(st, st.owners, 1 / 32)
    end
    raw = joinpath(dir, "phase.raw")
    save_checkpoint(raw, st)
    expected = deserialize(raw)
    for j = 0:25
        GC.gc(false)
        cost = @timed load_checkpoint!(st, raw)
        @test isequal(HybridPlasmaPIC._checkpoint_state(st, st.owners), expected)
        println("restore,", join((j, cost.time, cost.bytes, cost.gctime, Int(Sys.maxrss())), ","))
    end
end
@testset "Stationary shear with a passive tracer" begin
    mktempdir(restore_study)
end
