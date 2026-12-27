# Run in a project with this checkout and CUDA, outside MPI.
# With --cost the same smooth state is used for both discretizations.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() ||
    error("A physical NVIDIA GPU and cuFFT are required")
CUDA.allowscalar(false)
const CU = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
device(a::Array{T,D}) where {D,T} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
const KP, KT = 1 / 4, 1 / 16

function plasma(T, n::NTuple{D}, dx, p, b, h, NB; operator = :paired_faces) where {D}
    ions = ParticleSet{D,T}(prod(n); m = T(1024))
    for (j, I) in enumerate(CartesianIndices(n)), d = 1:D
        ions.x[d][j] = (I[d] - 1) * T(dx)
    end
    fill!(ions.weight, T(dx)^D)
    ps = ParticleSet{D,T}(
        map(device, ions.x),
        map(device, ions.v),
        device(ions.weight),
        device(ions.id),
        device(ions.tag),
        ions.q,
        ions.m,
    )
    closure = FieldAlignedConductingElectrons(T(2); κ_parallel = T(KP), κ_perpendicular = T(KT))
    init!(
        cuda_hybrid_stepper(
            n,
            map(m -> T(dx) * m, n),
            HybridModel(closure),
            ps;
            dt = T(h),
            NB,
            shape = NGP(),
            pe = device(p),
            B = map(z -> device(fill(T(z), n)), b),
            heat_operator = operator,
        ),
    )
end

function check_orders(errors, low, high)
    orders = log2.(collect(errors[1:end-1]) ./ collect(errors[2:end]))
    println((; errors, orders))
    @test all(low .< orders .< high)
end

function space(T, D; b = (1, -2, 3), meshes = (8, 16, 32), projected = false)
    # Every axis has physical period four. The continuum solution uses
    # k=(π/2,...,π/2), while each face uses its own grid spacing.
    coefficient = KT * D + (KP - KT) * sum(b[1:D])^2 / sum(abs2, b)
    errors = map(meshes) do m
        n = ntuple(_ -> m, D)
        dx = 4 / m
        wave = [cospi(2 * (sum(Tuple(I)) - D) / m) for I in CartesianIndices(n)]
        p = T.(1 .+ wave ./ 4)
        st = plasma(T, n, dx, p, b, 1 / 512, 1)
        rate = CU._ch_scope(st) do
            out = st.work.adiabatic.rates[1]
            @test CU._cx_heat!(st, out, st.fields.pe, st.fields.n, st.fields.B)
            Array(out)
        end
        # Diagonals use the one-sided norm. Mixed terms use two centered derivatives.
        diagonal = KT * D + (KP - KT) * sum(abs2, b[1:D]) / sum(abs2, b)
        decay =
            diagonal * (2sinpi(1 / m) / dx)^2 + (coefficient - diagonal) * (sinpi(2 / m) / dx)^2
        discrete = maximum(abs, rate .+ (decay / 4) .* wave)
        @test discrete <= 4D * eps(T) / dx^2
        @test abs(sum(Float64, rate)) <= 8eps(T) * length(rate)
        continuum = maximum(abs, rate .+ ((π / 2)^2 * coefficient / 4) .* wave)
        # An additional projection separates the resolved mode from
        # high-frequency quantization in the sampled pressure profile.
        amplitude = sum(rate .* wave) / sum(abs2, wave)
        resolved = abs(amplitude + (π / 2)^2 * coefficient / 4)
        println((; T, D, m, b, discrete, continuum, resolved))
        return projected ? resolved : continuum
    end
    check_orders(errors, 1.8, 2.2)
end

function time_refinement(T, D)
    n = ntuple(_ -> 4, D)
    wave = [cospi((I[1] - 1) + (sum(Tuple(I)) - I[1] - D + 1) / 2) for I in CartesianIndices(n)]
    p = T.(1 .+ wave ./ 4)
    # k=(π,π/2,π/2) restricted to active axes. A Nyquist diagonal
    # survives, while its cross terms vanish. B=(1,1,1).
    diagonal = KT + (KP - KT) / 3
    decay = diagonal * (4 + 2(D - 1)) + ((D - 1) * (D - 2)) * (KP - KT) / 3
    h = T(2.5 / D)
    z = decay * h
    rk(x) = 1 + x + x^2 / 2 + x^3 / 6 + x^4 / 24
    errors = map((1, 2, 4)) do NB
        st = plasma(T, n, 1, p, (1, 1, 1), h, NB)
        evolved = CU._ch_scope(st) do
            f = st.candidate
            CU._cx_evolve_pressure!(st, f.B, f.pe, st.fields.opening, h)
            @test all(a -> maximum(abs, Array(a) .- 1) <= 64eps(T), f.B)
            Array(f.pe)
        end
        discrete = maximum(abs, evolved .- (1 .+ (rk(-z / NB)^NB / 4) .* wave))
        @test discrete <= 32eps(T)
        @test abs(sum(Float64, evolved) - prod(n)) <= 8eps(T) * prod(n)
        temporal = maximum(abs, evolved .- (1 .+ (exp(-z) / 4) .* wave))
        println((; T, D, NB, h, discrete, temporal))
        return temporal
    end
    check_orders(errors, 3.7, 5.2)
end

function coupled(T, D)
    # Along a lattice diagonal all active velocities coincide. The
    # magnetic field stays parallel to the force. NGP leaves the first
    # predictor in the original cell. The only evolving row in this
    # symmetry class is pressure with a frozen, nonuniform velocity.
    m, h = 8, 1 / 4
    n = ntuple(_ -> m, D)
    j(I) = mod1(sum(Tuple(I)) - D + 1, m)
    b = ntuple(d -> d <= D ? 1 : 0, 3)
    seed = T[1 + cospi(2i / m) / 4 for i = 0:m-1]
    p = [seed[j(I)] for I in CartesianIndices(n)]
    # Dense Fourier differentiation from the real modes on this grid.
    deriv = [
        sum(-(2π * k / m) * sinpi(2k * (i - l) / m) for k = 1:(m÷2-1)) * 2 / m for i = 1:m, l = 1:m
    ]
    u = -(h / (2 * 1024)) .* (deriv * seed)
    second(y) = circshift(y, 1) + circshift(y, -1) - 2y
    central(y) = (circshift(y, -1) - circshift(y, 1)) / 2
    function rhs(y)
        heat = (D * KT + KP - KT) .* second(y) + (D - 1) * (KP - KT) .* central(central(y))
        return heat - D .* (u .* (deriv * y) + 2 .* y .* (deriv * u))
    end
    for NB in (1, 2)
        st = plasma(T, n, 1, p, b, h, NB)
        state = cuda_hybrid_host_snapshot(step!(st))
        y = Float64.(seed)
        dt = h / NB
        for _ = 1:NB
            a = rhs(y)
            c = rhs(y + (dt / 2) * a)
            d = rhs(y + (dt / 2) * c)
            e = rhs(y + dt * d)
            y += (dt / 6) * (a + 2c + 2d + e)
        end
        a = [u[j(I)] for I in CartesianIndices(n)]
        @test all(v -> maximum(abs, v - a) < 32eps(T), state.opening.ui[1:D])
        @test all(c -> maximum(abs, state.fields.B[c] .- b[c]) < 64eps(T), 1:3)
        err = maximum(abs, state.fields.pe - [y[j(I)] for I in CartesianIndices(n)])
        @test err < 32eps(T)
        @test maximum(abs, state.fields.pe - p) > 0.005
        println((; T, D, NB, coupled_error = err))
    end
end

function costs(T, D, m, operator)
    n = ntuple(_ -> m, D)
    p = [T(1 + cospi(2 * (sum(Tuple(I)) - D) / m) / 4) for I in CartesianIndices(n)]
    st = plasma(T, n, 1, p, (1, 1, 1), 1 / 128, 1; operator)
    for _ = 1:3
        step!(st)
    end
    GC.gc(true)
    CUDA.synchronize()
    println((; T, D, m, operator, live = CUDA.used_memory()))
    for trial = 1:15
        t = CUDA.@timed step!(st)
        println((; trial, t.time, t.cpu_bytes, t.gpu_bytes))
    end
    trace = (CUDA.@profile external = false step!(st)).device
    copies = Dict{Tuple{String,Int},Int}()
    for i in eachindex(trace.name)
        x = strip(trace.name[i])
        startswith(x, "[copy ") || continue
        key = (x, Int(trace.size[i]))
        copies[key] = get(copies, key, 0) + 1
    end
    @test !isempty(copies)
    for ((name, bytes), calls) in sort!(collect(copies); by = first)
        println((; name, bytes, calls))
    end
    s = cuda_hybrid_host_snapshot(st)
    @test s.step == 19 && minimum(s.fields.pe) > 0
    @test s.fields.pe != p
    println((; low = minimum(s.fields.pe), high = maximum(s.fields.pe)))
end

println((; julia = VERSION, cuda = Base.pkgversion(CUDA), gpu = CUDA.name(CUDA.device())))
if isempty(ARGS)
    @testset "Paired conduction" begin
        for T in (Float32, Float64), D = 1:3
            space(T, D)
            time_refinement(T, D)
            coupled(T, D)
        end
    end
elseif ARGS == ["--refine"]
    @testset "Refined resolved mode and same-sign pointwise check" begin
        for T in (Float32, Float64), D = 1:3
            space(T, D; meshes = (16, 32, 64), projected = true)
            space(T, D; b = (1, 2, 3))
        end
    end
elseif ARGS == ["--cost"]
    @testset "Paired conduction costs" begin
        for (T, D, m) in ((Float32, 2, 64), (Float64, 3, 16))
            for operator in (:spectral, :paired_faces)
                costs(T, D, m, operator)
            end
        end
    end
else
    error("Use --refine, --cost or no arguments")
end
