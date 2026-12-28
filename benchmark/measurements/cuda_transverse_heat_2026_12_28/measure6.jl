include("warm.jl")
for T in (Float32, Float64)
    for mode in (:face, :harmonic, :spitzer)
        for equal in (mode === :face ? (false,) : (false, true))
            @show mode T equal
            st = init!(mode === :face ? face(T) : cold(T, mode; equal))
            before = cuda_hybrid_host_snapshot(st)
            if mode === :face
                rate = heating(st)
                expected = -ldexp(T(4), -120)
                @show T expected rate[1] rate[1] / expected extrema(rate) sum(Float64, rate)
            end
            flush(stdout)
            try
                step!(st)
                saved = cuda_hybrid_host_snapshot(st)
                @show saved.policy extrema(saved.fields.pe)
                if mode !== :face
                    @show saved.opening.ui[1] saved.fields.B[2]
                end
                if !equal
                    name = "$(ARGS[1])_$mode$T"
                    save_checkpoint("$name.raw", st)
                    archive_run("$name.arch", st; rng_seed = 0)
                end
            catch e
                println("trial failed ", sprint(showerror, e))
                @show isequal(before, cuda_hybrid_host_snapshot(st))
            end
            flush(stdout)
        end
    end
    for (func, name) in ((() -> face(T), "face$T"), (() -> cold(T, :spitzer), "cold$T"))
        try
            profile(func, name)
        catch e
            println("timing failed ", sprint(showerror, e))
        end
    end
end

for T in (Float32, Float64)
    for axis = 1:3
        st = init!(face(T; axis, flow = true))
        rate = heating(st)
        expected = -ldexp(T(4), -120)
        @show T axis expected rate[1] rate[1] / expected extrema(rate)
        flush(stdout)
        try
            s = cuda_hybrid_host_snapshot(step!(st))
            @show s.policy extrema(s.fields.pe)
            save_checkpoint("$(ARGS[1])_flow$axis$T.raw", st)
            archive_run("$(ARGS[1])_flow$axis$T.arch", st; rng_seed = 0)
        catch e
            println("flow failed ", sprint(showerror, e))
        end
        flush(stdout)
    end
    try
        profile(() -> face(T; flow = true), "flow$T")
    catch e
        println("flow timing failed ", sprint(showerror, e))
    end
end
