function benchmark_stage91(st, policy)
    K91._ch_scope(st) do
        w, f = st.work, st.fields
        K91._chg_density_inverse!(st, w.ninv, f.n)
        K91._chg_stage!(
            st,
            st.cgl.stage,
            w.pe,
            w.gradp[1],
            w.E,
            w.J,
            f.B,
            f.n,
            f.ui,
            w.ninv,
            policy,
        )
        CUDA.synchronize(st.stream)
    end
end
function benchmark_stages91()
    n = 64
    law = CGLElectrons(0.125, 0.25, 1.0, 1.0)
    for tilt in (0.0, 1 / 16, 0.75)
        B = (ones(n), fill(tilt, n), fill(tilt / 2, n))
        st = init!(build91(law, n; B))
        elapsed = (Float64[], Float64[])
        bytes = (Int[], Int[])
        gpu = (Int[], Int[])
        for policy = 1:2
            benchmark_stage91(st, policy)
        end
        for iter = 1:15, policy in (iseven(iter) ? (1, 2) : (2, 1))
            t = CUDA.@timed benchmark_stage91(st, policy)
            push!(elapsed[policy], 1e6 * t.time)
            push!(bytes[policy], t.cpu_bytes)
            push!(gpu[policy], t.gpu_bytes)
        end
        mid(a) = sort(a)[8]
        println(
            "CGL policy 1 vs 2 median of 15 tilt=",
            tilt,
            " μs ",
            map(mid, elapsed),
            " hostB ",
            map(mid, bytes),
            " gpuB ",
            map(mid, gpu),
        )
        g = FourierGrid((n,), (Float64(n),))
        f = HybridFields{1,Float64}((n,); anisotropic = true)
        f.n .= 1.0
        foreach(copyto!, f.B, B)
        H91._anisotropic_pressure_force!(f, f.n, f.B, law, g)
        bytes_serial = @allocated H91._anisotropic_pressure_force!(f, f.n, f.B, law, g)
        t = @elapsed for _ = 1:100
            H91._anisotropic_pressure_force!(f, f.n, f.B, law, g)
        end
        println("serial tilt=", tilt, " μs ", 1e4 * t, " bytes/call ", bytes_serial)
        flush(stdout)
    end
end
benchmark_stages91()
