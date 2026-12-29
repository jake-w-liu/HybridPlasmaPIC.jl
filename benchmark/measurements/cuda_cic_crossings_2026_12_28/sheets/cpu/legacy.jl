using HybridPlasmaPIC, FFTW, Test, Serialization
FFTW.set_num_threads(1)
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads()
include("../trajectory.jl")
function setup(m, shape; options...)
    g = FourierGrid((m,), (8.0f0,))
    rows = fullrows(Val(1), Float32, :classical, m, 0.5, true)
    st = ElectrostaticPIC(g, rows; shape, options...)
    return init_espic!(st, rows), rows
end
function sample(st, rows)
    for i = 1:5
        step_espic!(st, rows, 1.0f0 / 128)
    end
    times = Float64[]
    allocation = 0
    for k = 1:5
        gc = @timed for i = 1:20
            step_espic!(st, rows, 1.0f0 / 128)
        end
        println((; batch = k, duration = gc.time, bytes = gc.bytes, gctime = gc.gctime))
        push!(times, gc.time / 20)
        allocation = gc.bytes ÷ 20
    end
    println((;
        N = length(rows[1].id) * 2,
        median_ms = sort(times)[3] * 1000,
        allocation,
        payload_bytes = Base.summarysize(st.collection),
    ))
end
@testset "pre-change files" begin
    for shape in (CIC(), TSC(), NGP(), PCS())
        file(suffix) = joinpath(first(ARGS), string(nameof(typeof(shape)), ".", suffix))
        if "save" in ARGS
            st, rows = setup(128, shape)
            for _ = 1:9
                step_espic!(st, rows, 1.0f0 / 128)
            end
            save_checkpoint(file("raw"), st, rows)
            archive_run(file("arc"), st, rows; rng_seed = 1)
            step_espic!(st, rows, 1.0f0 / 64)
            save_checkpoint(file("then"), st, rows)
        else
            for (load, name) in ((load_checkpoint!, "raw"), (load_archive!, "arc"))
                st, rows = setup(128, shape)
                for ps in rows, a in (ps.x..., ps.v..., ps.id, ps.tag, ps.weight)
                    resize!(a, 16)
                end
                load(st, rows, file(name))
                @test isequal(HybridPlasmaPIC._checkpoint_state(st, rows), deserialize(file("raw")))
                step_espic!(st, rows, 1.0f0 / 64)
                @test isequal(
                    HybridPlasmaPIC._checkpoint_state(st, rows),
                    deserialize(file("then")),
                )
                st, rows = setup(128, shape; particle_coordinates = :compensated)
                @test_throws ArgumentError load(st, rows, file(name))
            end
        end
    end
end
sample(setup(16384, CIC())...)
if !("save" in ARGS)
    sample(setup(16384, CIC(); particle_coordinates = :compensated)...)
end
@show Sys.maxrss()
