using HybridPlasmaPIC, Test, LinearAlgebra
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("physical CUDA")
CUDA.allowscalar(false)
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function empty_particles()
    p = ParticleSet{3,Float64}(0; q = -1, m = 1)
    return ParticleSet{3,Float64}(
        map(dev, p.x),
        map(dev, p.v),
        dev(p.weight),
        dev(p.id),
        dev(p.tag),
        p.q,
        p.m,
    )
end
function divergence(n, F, T)
    peak = zero(T)
    for I in CartesianIndices(n)
        value = zero(T)
        for d = 1:3
            a = F[d]
            ref = T(a[I])
            for j = 1:n[d]
                i = I[d] - j
                i == 0 && continue
                sample = T(a[Base.setindex(Tuple(I), j, d)...])
                value += (sample - ref) * T(pi) * (-1)^abs(i) / (n[d] * sinpi(T(i) / n[d]))
            end
        end
        peak = max(peak, abs(value))
    end
    peak
end
function testfield(n)
    println((
        VERSION,
        pathof(HybridPlasmaPIC),
        CUDA.name(CUDA.device()),
        pkgversion(CUDA),
        Threads.nthreads(),
        BLAS.get_num_threads(),
    ))

    tol = 256eps()
    started = accepted = 0
    best = 0.0
    st = cuda_implicit_empic(
        n,
        Float64.(n),
        empty_particles();
        dt = 1 / 4,
        c = 2,
        nonlinear_atol = 1e-10,
    )
    for (i, j) in ((1, 1), (1, 2), (1, 3), (1, 4), (1, 5)),
        level in (128.0, 160.0, 192.0, 224.0, 256.0, 320.0, 384.0, 448.0),
        ratio in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0)

        for a in (st.fields.E..., st.fields.B...)
            fill!(a, 0.0)
        end
        fill!(st.fields.E[2], level)
        b = [
            eps(level) * ratio * cospi(2 * (i * (I[1] - 1) / n[1] + j * (I[2] - 1) / n[2])) for
            I in CartesianIndices(n)
        ]
        copyto!(st.fields.B[3], b)
        CUDA.synchronize()
        init!(st)
        started += 1
        try
            step!(st)
        catch e
            e isa ArgumentError && occursin("constraint residual", sprint(showerror, e)) ||
                rethrow()
            continue
        end
        accepted += 1
        F = map(Array, st.fields.E)
        peak = divergence(n, F, Float64)
        rep = st.latest.gauss
        best = max(best, peak / max(1e-24, rep))
        if peak > tol * 1.001 && rep < tol
            high = divergence(n, F, BigFloat)
            s = cuda_implicit_em_host_snapshot(st)
            println((;
                i,
                j,
                level,
                ratio,
                n,
                started,
                accepted,
                tol,
                peak = Float64(high),
                excess = Float64(high / tol),
                reported = s.latest.gauss,
                ampere = s.latest.ampere,
                faraday = s.latest.faraday,
            ))
            flush(stdout)
            return
        end
    end
    println((; n, started, accepted, best))
end
for n in ((3, 5, 3), (3, 11, 3), (3, 7, 3))
    testfield(n)
    flush(stdout)
end
