include(joinpath(pwd(), "benchmark/raycon_history.jl"))
println((;
    VERSION,
    cpu = Sys.CPU_NAME,
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
))
flush(stdout)
for ions in (false, true)
    label = ions ? "ion" : "electron"
    paths = map(a -> joinpath(a, label), ARGS)
    @testset "32 steps fresh process $label" begin
        read_history(first(paths), paths[2:end], ions)
        for path in paths[2:end]
            read_history(path, [], ions)
        end
    end
    flush(stdout)
end
println("Reader complete")
flush(stdout)
