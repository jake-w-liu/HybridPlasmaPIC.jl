using HybridPlasmaPIC, LinearAlgebra, Serialization, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("GPU and cuFFT required")
CUDA.allowscalar(false)
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
println((; VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device())))
include(joinpath(pwd(), "test/device/support/cuda_implicit_yee_em.jl"))

function wave(n, variable)
    p = ParticleSet{1,Float64}(n; q = -1, m = 1)
    p.x[1] .= (0:n-1) .+ 0.25
    p.v[2] .= 0.01 .* sinpi.(2 .* p.x[1] ./ n)
    p.weight .= 1.0
    st = cuda_implicit_yee_em_stepper(
        (n,),
        (Float64(n),),
        resident(p);
        dt = 1 / 8,
        c = 2.0,
        background_charge = 1.0,
        variable_dt = variable,
    )
    return init!(st)
end

function paired(mode, directory, n, variable)
    wave(n, variable)
    setup = @timed wave(n, variable)
    st = setup.value
    times, sizes = Float64[], Int[]
    for k = 1:41
        h = variable && isodd(k) ? 1 / 16 : 1 / 8
        x = @timed step!(st; dt = h)
        if k > 10
            push!(times, 1e3 * x.time)
            push!(sizes, x.bytes)
        end
    end
    cuda_implicit_yee_em_host_diagnostics(st)
    d = @timed cuda_implicit_yee_em_host_diagnostics(st)
    file = joinpath(directory, "ordinary-$n-$variable")
    s = snapshot(st)
    stats(x) = (ms = 1000 * x.time, bytes = x.bytes)
    println((;
        n,
        variable,
        setup = stats(setup),
        diagnostics = stats(d),
        trials = st.last.iterations,
        median_ms = sort(times)[16],
        median_host_bytes = sort(sizes)[16],
        status_words = length(st.status),
        times,
        sizes,
    ))
    if mode == "before"
        save_checkpoint(file, st)
        serialize(file * ".next", snapshot(step!(st)))
        load_checkpoint!(st, file)
    end
    mktempdir() do root
        path = joinpath(root, "state")
        save_checkpoint(path, st)
        saved = @timed save_checkpoint(path, st)
        load_checkpoint!(st, file)
        loaded = @timed load_checkpoint!(st, file)
        @test isequal(s, snapshot(st))
        @test isequal(deserialize(file * ".next"), snapshot(step!(st)))
        println((;
            save = stats(saved),
            load = stats(loaded),
            file = filesize(file),
            peak = Sys.maxrss(),
        ))
    end
    flush(stdout)
end
mode, directory = ARGS
@assert mode in ("before", "after")
mode == "before" && mkdir(directory)
@testset "Cross-build wave replay" begin
    for n in (256, 4096), variable in (false, true)
        paired(mode, directory, n, variable)
    end
end
