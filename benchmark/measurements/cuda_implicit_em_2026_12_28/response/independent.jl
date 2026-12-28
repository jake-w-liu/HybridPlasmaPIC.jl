using HybridPlasmaPIC, Test, LinearAlgebra
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("CUDA and cuFFT required")
CUDA.allowscalar(false)
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
device(p::ParticleSet{1,T}) where {T} =
    ParticleSet{1,T}(map(dev, p.x), map(dev, p.v), dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
snapshot(s) = cuda_implicit_em_host_snapshot(s)
function skew(x)
    a, b, c = x
    [0.0 -c b; c 0.0 -a; -b a 0.0]
end
function spectral(T, n)
    D = length(n)
    L = T.((5.3, 8.1, 3.7)[1:D])
    m = (1, -2, 1)[1:D]
    meta = HybridPlasmaPIC.SpectralOperators._fourier_metadata(n, L)
    k = [d <= D ? Float64(meta.kvec[d][mod(m[d], n[d])+1]) : 0.0 for d = 1:3]
    wavenumbers = map(a -> X._CXVector{T}(a), meta.kvec)
    s = (; g = (; k = wavenumbers), status = X._CHStatus(undef, 9), stream = CUDA.stream())
    w = X._cpem_spectral_workspace(n, T)
    a, b = ntuple(_ -> X._cpem_field_storage(T, n), 2)
    C = im * skew(k)
    U = Matrix{ComplexF64}(I, 3, 3)
    E = [0.25 - 0.5im, 0.125 + 0.75im, -0.375 + 0.125im]
    B = (I - k * k' / dot(k, k)) * [-0.25 + 0.125im, 0.625 + 0.25im, 0.125 - 0.125im]
    J = [0.125 + 0.5im, -0.25 + 0.25im, 0.375 - 0.125im]
    r0 = im * dot(k, E)
    r1 = -0.125 + 0.0625im
    h, c2 = 3 / 16, 9 / 4
    # Independent linear system for two fields, all three current components and the Lagrange multiplier.
    A = zeros(ComplexF64, 10, 10)
    A[1:3, 1:3] = U
    A[1:3, 4:6] = -h * c2 / 2 * C
    A[1:3, 7:9] = h * U
    A[4:6, 1:3] = h / 2 * C
    A[4:6, 4:6] = U
    A[7:9, 7:9] = U
    A[7:9, 10] = -k
    A[10, 7:9] = im * k
    rhs = [E + h * c2 / 2 * C * B; B - h / 2 * C * E; J; (r0 - r1) / h]
    expected = A \ rhs
    unit = [cispi(2 * sum(d -> m[d] * (I[d] - 1) / n[d], 1:D)) for I in CartesianIndices(n)]
    project(z) = real.(z .* unit)
    for (arr, z) in zip((a.E..., a.B..., b.Jraw..., a.rho, b.rho), (E..., B..., J..., r0, r1))
        copyto!(arr, T.(project(z)))
    end
    fill!(s.status, 0)
    X._cpem_solve!(s, w, a, b, h, c2)
    X._cpem_check!(s, w, a, b, h, c2)
    CUDA.synchronize()
    record = Array(s.status)
    X._ch_check_status(record, "independent spectral system")
    residual = maximum(reinterpret(Float64, record[5:9]))
    errs = map(enumerate((b.E..., b.B..., b.J...))) do (i, arr)
        maximum(abs, Array(arr) .- project(expected[i]))
    end
    println((; n, T, maxerror = maximum(errs), residual))
    @test maximum(errs) < 128eps(T)
    @test residual < 128eps(T)
end
function lorentz(T, shape)
    n = (5,)
    p = ParticleSet{1,T}(1; q = -0.75, m = 0.5)
    fill!(p.weight, 0)
    p.x[1][1] = T(0.125)
    v = [0.75, -0.625, 0.375]
    for i = 1:3
        p.v[i][1] = T(v[i])
    end
    e = [0.25, -0.375, 0.125]
    b = [0.5, 0.75, -0.25]
    seed(z) = ntuple(i -> dev(fill(T(z[i]), n)), 3)
    h = 0.125
    st = init!(cuda_implicit_empic(n, T.(n), device(p); dt = h, shape, E = seed(e), B = seed(b)))
    a = h * (p.q / p.m)
    R = -skew(b)
    w = v
    vmax = 0.0
    for _ = 1:20
        w = (I - a * R / 2) \ ((I + a * R / 2) * w + a * e)
        step!(st)
        data = snapshot(st)
        measured = Float64.(collect(first.(only(data.species).v)))
        vmax = max(vmax, maximum(abs, measured - w))
        @test all(d -> all(==(T(e[d])), data.fields.E[d]), 1:3)
        @test all(d -> all(==(T(b[d])), data.fields.B[d]), 1:3)
        @test st.latest.velocity <= 64eps(T)
    end
    println((; T, shape, maxvelocity = vmax / eps(T)))
    @test vmax <= 100eps(T)
end
function refresh(T)
    n = (5,)
    function make(q, w, u)
        p = ParticleSet{1,T}(5; q, m = 1)
        p.x[1] .= 0:4
        p.v[2] .= u
        p.weight .= w
        device(p)
    end
    live = [make(-1, 0.5, 0.125), make(1, 0.5, -0.125)]
    s = init!(cuda_implicit_empic(n, T.(n), live; dt = 1 / 8))
    @test s.relaxation == 256 / 257
    for ps in live
        fill!(ps.weight, one(T))
    end
    @test_throws ArgumentError step!(s)
    init!(s)
    @test s.relaxation == 128 / 129
    @test step!(s) === s
    @test s.latest.iterations == 2
    mktempdir() do d
        path = joinpath(d, "raw")
        save_checkpoint(path, s)
        original = snapshot(step!(s))
        for ps in live
            fill!(ps.weight, T(0.5))
        end
        init!(s)
        @test s.relaxation == 256 / 257
        load_checkpoint!(s, path)
        @test s.relaxation == 128 / 129
        @test isequal(snapshot(step!(s)), original)
    end
    record = CUDA.@timed step!(s)
    println((;
        T,
        record.gpu_bytes,
        record.cpu_bytes,
        record.time,
        iterations = s.latest.iterations,
    ))
    @test record.gpu_bytes == 0
end
@testset "Independent response controls" begin
    for T in (Float32, Float64)
        for n in ((5,), (5, 7), (5, 7, 3))
            spectral(T, n)
        end
        for shape in (CIC(), TSC(), PCS())
            lorentz(T, shape)
        end
        refresh(T)
    end
end
function cancelled(T)
    n = (3,)
    A = T(0x1p56)
    function make(q, w, u)
        p = ParticleSet{1,T}(3; q, m = T(0x1p76))
        p.x[1] .= 0:2
        p.weight .= w
        p.v[2] .= u
        device(p)
    end
    rows = [make(1, A, 0.25), make(1, 1, 0.125), make(-1, A, 0.25), make(-1, 1, -3)]
    for order in ([1, 2, 3, 4], [3, 1, 4, 2], [2, 4, 3, 1])
        s = init!(
            cuda_implicit_empic(n, T.(n), rows[order]; dt = 0.125, mobile = map(!=(4), order)),
        )
        shot = snapshot(step!(s))
        @test all(iszero, shot.fields.rho)
        @test shot.fields.Jraw[2] == shot.fields.J[2] == fill(T(1 / 8), n)
        @test shot.fields.E[2] == fill(T(-1 / 64), n)
        @test shot.latest.work[2] ==
              shot.latest.work[3] ==
              shot.latest.work[4] ==
              -shot.latest.work[5]
        @test shot.latest.ampere == 0.0
    end
end
function splitweights(T)
    n = (5,)
    function make(w)
        p = ParticleSet{1,T}(5; q = -1, m = 1)
        p.x[1] .= 0:4
        p.weight .= w
        p.v[2] .= 1 / 8
        device(p)
    end
    w = T[0, 0.25, 0.5, 0.75, 1]
    s = init!(
        cuda_implicit_empic(n, T.(n), [make(w), make(1 .- w)]; dt = 0.125, background_charge = 1),
    )
    @test s.relaxation == 256 / 257
    for j = 1:20
        a = snapshot(step!(s))
        phase = 2j * atan(1 / 16)
        @test maximum(abs, a.fields.E[2] .- sin(phase) / 8) < 100eps(T)
        @test all(p -> maximum(abs, p.v[2] .- cos(phase) / 8) < 100eps(T), a.species)
        @test maximum(abs, a.fields.rho) <= 32eps(T)
        @test maximum(x -> maximum(abs, x), a.fields.B) <= 32eps(T)
    end
end
@testset "Opposite and spatially split populations" begin
    for T in (Float32, Float64)
        cancelled(T)
        splitweights(T)
    end
end
module Oscillation
file = joinpath(@__DIR__, "..", "cost.jl")
Base.include_string(@__MODULE__, first(split(read(file, String), "@testset \"Synchronized")), file)
@testset "Oscillation size and allocation controls" begin
    for T in (Float32, Float64), n in ((9, 9, 9), (17, 17, 17), (33, 33, 33))
        st = build(n, T)
        for i = 1:4
            step!(st)
        end
        @test check(st, T) == 4
        data = map(_ -> sample(st), 1:16)
        @test check(st, T) == 20
        @test maximum(t -> t[3], data) == 0
        println((;
            T,
            n,
            iterations = maximum(last, data),
            medians = ntuple(i -> median(t[i] for t in data), 3),
        ))
        GC.gc(true)
        CUDA.reclaim()
    end
end
end
