function measure_work()
    n = (4, 5)
    for law in (
        (; pair_supply = (; pairlaw..., capacity = 1024, rate = 2048)),
        (; photoionization = (; photolaw..., capacity = 1024, hazard = 4)),
        (; photoionization = (; photolaw..., capacity = 65536, hazard = 0)),
    )
        fresh() = init!(setup(n, Float32, CIC(); law...))
        trial = fresh()
        step!(trial)
        diagnose(trial)
        s = fresh()
        label = only(keys(law))
        capacity = first(law).capacity
        function sample(f, op)
            m = CUDA.@timed f()
            println((;
                label,
                capacity,
                op,
                m.time,
                m.cpu_bytes,
                m.gpu_bytes,
                peak = Sys.maxrss(),
                s.step,
                s.pair_supply.born,
            ))
            return m.value
        end
        sample(fresh, :setup)
        for i = 1:9
            sample(() -> step!(s), :step)
        end
        sample(() -> diagnose(s), :diagnostic)
        mktempdir() do dir
            other = fresh()
            path = joinpath(dir, "cost")
            save_checkpoint(path, trial)
            load_checkpoint!(other, path)
            sample(() -> save_checkpoint(path, s), :save)
            sample(() -> load_checkpoint!(other, path), :load)
            @test isequal(snapshot(s), snapshot(other))
        end
    end
end
@testset "Warm synchronized resource measurements" begin
    measure_work()
end
flush(stdout)
