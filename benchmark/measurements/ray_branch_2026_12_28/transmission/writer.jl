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
    path = joinpath(ARGS[1], label)
    @testset "128 steps $label" begin
        write_history(path, ions)
    end
    flush(stdout)
end
