using HybridPlasmaPIC, Test, LinearAlgebra
import CUDA, MPI
@assert !MPI.Initialized() && !haskey(ENV, "PMI_RANK")
@assert startswith(pathof(HybridPlasmaPIC), pwd()) && VERSION == v"1.13.5"
@show VERSION pathof(HybridPlasmaPIC) Base.pkgversion(CUDA) CUDA.name(CUDA.device())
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
function strict_and_relaxed(variable_dt, n)
    println((
        VERSION,
        pathof(HybridPlasmaPIC),
        CUDA.name(CUDA.device()),
        pkgversion(CUDA),
        Threads.nthreads(),
        BLAS.get_num_threads(),
        variable_dt,
    ))

    tol = 256eps()
    started = expected = accepted = same = wrong = unsafe = oldunsafe = 0
    best = 1.0
    function build(constraint_atol)
        return cuda_implicit_empic(
            n,
            Float64.(n),
            empty_particles();
            dt = 1 / 4,
            c = 2,
            nonlinear_atol = 1e-10,
            constraint_atol,
            variable_dt,
        )
    end
    st = build(tol)
    relaxed = build(1e-10)
    grids =
        n == (7, 11, 3) ? ((1, 1), (2, 4), (2, 2), (3, 5), (1, 5)) :
        ((1, 1), (1, 2), (1, 3), (1, 4), (1, 5))
    levels =
        n == (7, 11, 3) ?
        (192.0, 256.0, 288.0, 384.0, 512.0, 576.0, 768.0, 1024.0, 1536.0, 2048.0) :
        (128.0, 160.0, 192.0, 224.0, 256.0, 320.0, 384.0, 448.0)
    ratios =
        n == (7, 11, 3) ? (0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0) :
        (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0)
    for (i, j) in grids, level in levels, ratio in ratios
        b = [
            eps(level) * ratio * cospi(2 * (i * (I[1] - 1) / n[1] + j * (I[2] - 1) / n[2])) for
            I in CartesianIndices(n)
        ]
        for state in (st, relaxed)
            for a in (state.fields.E..., state.fields.B...)
                fill!(a, 0.0)
            end
            fill!(state.fields.E[2], level)
            copyto!(state.fields.B[3], b)
            CUDA.synchronize()
            init!(state)
        end
        started += 1
        step!(relaxed)
        F = map(Array, relaxed.fields.E)
        peak = divergence(n, F, Float64)
        if 0.9999tol < peak < 1.0001tol
            peak = Float64(divergence(n, F, BigFloat))
        end
        peak <= tol && (expected += 1)
        peak > tol && relaxed.latest.gauss <= tol && (oldunsafe += 1)
        try
            step!(st)
        catch e
            e isa ArgumentError && occursin("constraint residual", sprint(showerror, e)) ||
                rethrow()
            if peak <= tol
                wrong += 1
            end
            @test st.step == 0
            continue
        end
        accepted += 1
        if peak > tol
            unsafe += 1
            @show i j level ratio peak tol st.latest.gauss
        end
        @test map(Array, st.fields.E) == F
        @test map(Array, st.fields.B) == map(Array, relaxed.fields.B)
        @test st.latest.work == relaxed.latest.work
        for f in (:ampere, :faraday, :continuity, :iterations, :velocity)
            @test isequal(getproperty(st.latest, f), getproperty(relaxed.latest, f))
        end
        if relaxed.latest.gauss <= tol
            same += 1
            @test isequal(st.latest, relaxed.latest)
            continue
        end
        @test isapprox(st.latest.gauss, peak; rtol = 1e-10)
        if n == (7, 11, 3) && i == 1 && j == 1 && ratio == 2.0 && level == 192.0
            oracle = Float64(divergence(n, F, BigFloat))
            @show i j level ratio oracle tol st.latest.gauss relaxed.latest.gauss st.latest.ampere st.latest.faraday
            mktempdir() do dir
                path = joinpath(dir, "fixed")
                arch = joinpath(dir, "archive")
                save_checkpoint(path, st)
                archive_run(arch, st; rng_seed = 8)
                for (load, file) in ((load_checkpoint!, path), (load_archive!, arch))
                    fresh = build(tol)
                    load(fresh, file)
                    @test isequal(
                        cuda_implicit_em_host_snapshot(fresh),
                        cuda_implicit_em_host_snapshot(st),
                    )
                end
            end
        end
    end
    println((; n, variable_dt, started, accepted, expected, same, wrong, unsafe, oldunsafe))
    flush(stdout)
    @test accepted == expected
    @test wrong == unsafe == 0
end
@testset "Oblique vacuum and endpoint constraints" for variable in (false, true)
    for n in ((7, 11, 3), (3, 5, 3), (3, 11, 3))
        strict_and_relaxed(variable, n)
    end
end
