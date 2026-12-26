# Parallel propagation at unit density, guide field and q/m.
# The transverse tension factor A = 1 - (p_parallel - p_perp)/|B|^2
# enters both the ion acceleration and the Hall part of Faraday.
# For exp(i(kx + wt)) we have w u = k A b and w b = k u + k^2 A b.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("A physical GPU is required")
CUDA.allowscalar(false)
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)

function wave(n, T, h, branch; cost = false)
    D = length(n)
    k = 2pi / n[1]
    amplitude = 1 / 32
    magnitude = hypot(1.0, amplitude)
    A = 1 - (3 / 8 / magnitude^2 - magnitude / 8) / magnitude^2
    beta = A * k^2
    omega = (beta + branch * sqrt(beta^2 + 4beta)) / 2
    cold = (k^2 + branch * sqrt(k^4 + 4k^2)) / 2
    mode = [cispi(2 * (I[1] - 1) / n[1]) for I in CartesianIndices(n)]
    field = amplitude * mode
    p = ParticleSet{D,T}(prod(n))
    for (j, I) in enumerate(CartesianIndices(n))
        for d = 1:D
            p.x[d][j] = I[d] - 1
        end
        u = k * A * field[I] / omega
        p.v[2][j], p.v[3][j] = real(u), imag(u)
    end
    v = (map(dev, p.x), map(dev, p.v), dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
    ions = ParticleSet{D,T}(v...)
    B = map(dev, (ones(T, n), T.(real(field)), T.(imag(field))))
    model = HybridModel(CGLElectrons(T(1 / 8), T(3 / 8), one(T), one(T)))
    st = init!(cuda_hybrid_stepper(n, T.(n), model, ions; dt = T(h), B, shape = CIC(), NB = 2))
    cost && return st
    for _ = 1:Int(1 / h)
        step!(st)
    end
    state = cuda_hybrid_host_snapshot(st)
    f = state.fields
    b = complex.(Float64.(f.B[2]), Float64.(f.B[3]))
    v = only(state.species).v
    u = reshape(complex.(Float64.(v[2]), Float64.(v[3])), n)
    field_error = maximum(abs, b .- cis(omega) .* field) / amplitude
    velocity_error =
        maximum(abs, u .- (k * A / omega) * cis(omega * (1 - h / 2)) .* field) /
        (amplitude * abs(k * A / omega))
    frequency = angle(sum(b .* conj.(mode)))
    # Setting A to one removes the anisotropic force in both equations.
    phase_error = abs(frequency - omega)
    density_error = maximum(abs, Float64.(f.n) .- 1)
    divergence = cuda_hybrid_host_diagnostics(st).divergence_max
    result = (;
        n,
        T,
        h,
        branch,
        A,
        omega,
        cold_error = abs(frequency - cold),
        frequency,
        phase_error,
        field_error,
        velocity_error,
        density_error,
        divergence,
    )
    println(result)
    return result
end

println((; julia = VERSION, cuda = pkgversion(CUDA), gpu = CUDA.name(CUDA.device())))
function costs(n, T, dir)
    setup() = wave(n, T, 1 / 32, 1; cost = true)
    function sample(f, op, trial)
        r = CUDA.@timed f()
        println((; n, T, op, trial, r.time, r.cpu_bytes, r.gpu_bytes, peak = Sys.maxrss()))
        return r.value
    end
    st = setup()
    for trial = 1:5
        st = sample(setup, :setup, trial)
    end
    step!(st)
    for trial = 1:31
        sample(() -> step!(st), :step, trial)
    end
    a = cuda_hybrid_host_snapshot(st)
    k, amp = 2pi / n[1], 1 / 32
    b = hypot(1.0, amp)
    tension = 1 - (3 / 8 / b^2 - b / 8) / b^2
    beta = k^2 * tension
    freq = (beta + sqrt(beta^2 + 4beta)) / 2
    exact = [cispi(2 * (I[1] - 1) / n[1]) for I in CartesianIndices(n)]
    field = complex.(Float64.(a.fields.B[2]), Float64.(a.fields.B[3]))
    v = only(a.species).v
    u = reshape(complex.(Float64.(v[2]), Float64.(v[3])), n)
    field_error = maximum(abs, field ./ amp .- cis(freq) .* exact)
    velocity_error =
        maximum(abs, u ./ (amp * k * tension / freq) .- cis(freq * (1 - 1 / 64)) .* exact)
    @test a.step == 32 && a.time == 1
    @test field_error < 1e-3
    @test velocity_error < 1e-3
    println((; n, T, field_error, velocity_error))
    dest = setup()
    raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
    for (op, f) in (
        (:diagnose, () -> cuda_hybrid_host_diagnostics(st)),
        (:save, () -> save_checkpoint(raw, st)),
        (:load, () -> load_checkpoint!(dest, raw)),
        (:archive, () -> archive_run(archive, st; rng_seed = 0)),
        (:resume, () -> load_archive!(dest, archive)),
    )
        f()
        for trial = 1:3
            sample(f, op, trial)
        end
        op in (:load, :resume) && @test isequal(a, cuda_hybrid_host_snapshot(dest))
    end
    trace = (CUDA.@profile external = false step!(st)).device
    counts = Dict{Tuple{String,Int},Int}()
    for i in eachindex(trace.name)
        name = strip(trace.name[i])
        startswith(name, "[copy ") || continue
        key = (name, Int(trace.size[i]))
        counts[key] = get(counts, key, 0) + 1
    end
    @test !isempty(counts)
    for ((direction, bytes), calls) in sort!(collect(counts); by = first)
        println((; n, T, direction, bytes, calls))
    end
    flush(stdout)
end

if ARGS == ["--cost"]
    @testset "CGL costs and continuation" begin
        for T in (Float32, Float64), n in ((8, 4, 3), (32, 16, 8))
            mktempdir(dir -> costs(n, T, dir))
        end
    end
elseif isempty(ARGS)
    @testset "CGL circular branches" begin
        @testset "CGL waves $n $T $branch" for (n, T) in (
                ((8,), Float32),
                ((8,), Float64),
                ((8, 3), Float32),
                ((8, 3), Float64),
                ((8, 3, 2), Float32),
                ((8, 3, 2), Float64),
            ),
            branch in (-1, 1)

            results = map(h -> wave(n, T, h, branch), (1 / 8, 1 / 16, 1 / 32))
            for key in (:field_error, :velocity_error)
                errors = map(r -> getproperty(r, key), results)
                orders = log2.((errors[1] / errors[2], errors[2] / errors[3]))
                println((; n, T, branch, key, orders))
                @test all(p -> 1.8 < p < 2.2, orders)
                @test last(errors) < 0.001
            end
            @test last(results).phase_error < 0.001
            @test last(results).cold_error > 0.04
            @test maximum(r -> r.density_error, results) < 1e-5
            @test maximum(r -> r.divergence, results) <= 128eps(T)
        end
    end
else
    error("expected --cost or no arguments")
end
