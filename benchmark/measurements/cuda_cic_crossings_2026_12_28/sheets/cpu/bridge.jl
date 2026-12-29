using HybridPlasmaPIC, FFTW, Test, Serialization
FFTW.set_num_threads(1)
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads()
include("../trajectory.jl")
function setup(shape; opts...)
    g = FourierGrid((128,), (8.0f0,))
    rows = fullrows(Val(1), Float32, :classical, 128, 0.5, true)
    st = ElectrostaticPIC(g, rows; shape, opts...)
    return init_espic!(st, rows), rows
end
@testset "bidirectional pre-change compatibility" begin
    for shape in (CIC(), TSC(), NGP(), PCS())
        file(suffix) = joinpath(first(ARGS), string(nameof(typeof(shape)), ".", suffix))
        if "new" in ARGS
            for (opts, prefix) in (((;), "new"), ((; particle_coordinates = :compensated), "carry"))
                st, rows = setup(shape; opts...)
                for _ = 1:9
                    step_espic!(st, rows, 1 / 128)
                end
                save_checkpoint(file(prefix * ".raw"), st, rows)
                archive_run(file(prefix * ".arc"), st, rows; rng_seed = 1)
                if prefix == "new"
                    @test isequal(deserialize(file("raw")), deserialize(file("new.raw")))
                    @test isequal(
                        load_archive(file("arc")).state,
                        load_archive(file("new.arc")).state,
                    )
                    step_espic!(st, rows, 1 / 64)
                    @test isequal(
                        HybridPlasmaPIC._checkpoint_state(st, rows),
                        deserialize(file("then")),
                    )
                end
            end
        else
            for (load, name) in ((load_checkpoint!, "raw"), (load_archive!, "arc"))
                st, rows = setup(shape)
                load(st, rows, file("new." * name))
                @test isequal(HybridPlasmaPIC._checkpoint_state(st, rows), deserialize(file("raw")))
                step_espic!(st, rows, 1 / 64)
                @test isequal(
                    HybridPlasmaPIC._checkpoint_state(st, rows),
                    deserialize(file("then")),
                )
                @test_throws "unsupported electrostatic checkpoint schema" load(
                    st,
                    rows,
                    file("carry." * name),
                )
                @test isequal(
                    HybridPlasmaPIC._checkpoint_state(st, rows),
                    deserialize(file("then")),
                )
            end
        end
    end
end
@show Sys.maxrss()
