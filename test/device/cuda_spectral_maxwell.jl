using HybridPlasmaPIC, Test, LinearAlgebra
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("CUDA with cuFFT required")
CUDA.allowscalar(false)
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
function setup(n, T)
    L = ntuple(_ -> T(2π), length(n))
    meta = HybridPlasmaPIC.SpectralOperators._fourier_metadata(n, L)
    k = map(a -> X._CXVector{T}(a), meta.kvec)
    s = (; g = (; k), status = X._CHStatus(undef, 9), stream = CUDA.stream())
    w = X._cpem_spectral_workspace(n, T)
    opening, target = ntuple(_ -> X._cpem_field_storage(T, n), 2)
    return s, w, opening, target
end
function defects(s, w, opening, target, h, c2)
    X._cpem_check!(s, w, opening, target, h, c2)
    CUDA.synchronize()
    record = Array(s.status)
    X._ch_check_status(record, "spectral Maxwell control")
    return reinterpret(Float64, record[5:9])
end
function wave(n, T)
    s, w, a, b = setup(n, T)
    D = length(n)
    k = [Float64(i <= D) for i = 1:3]
    e = [-k[2], 1.0, 0.0]
    q = cross(k, e)
    k2 = sum(abs2, k)
    phase = [sum(d -> 2π * (I[d] - 1) / n[d], 1:D) for I in CartesianIndices(n)]
    x = cos.(phase)
    y = sin.(phase)
    h, c2 = 1 / 8, 4.0
    α = h * h * c2 * k2 / 4
    gain = (1 - α - h / 4) / (1 + α)
    for d = 1:3
        copyto!(a.E[d], T.(x .* e[d]))
        fill!(a.B[d], T(d / 8))
        copyto!(b.Jraw[d], T.(d / 8 .+ (e[d] / 4 + 3k[d]) .* x))
    end
    fill!(a.rho, zero(T))
    copyto!(b.rho, T.(y ./ 8))
    fill!(s.status, 0)
    X._cpem_solve!(s, w, a, b, h, c2)
    residual = defects(s, w, a, b, h, c2)
    tol = T === Float64 ? 5e-13 : 2e-6
    @test maximum(residual) < tol
    for d = 1:3
        E = (gain * e[d] - k[d] / (8k2)) .* x .- h * d / 8
        B = d / 8 .+ (h * (1 + gain) * q[d] / 2) .* y
        J = d / 8 .+ (e[d] / 4 + k[d] / (8h * k2)) .* x
        @test maximum(abs, Array(b.E[d]) - E) < tol
        @test maximum(abs, Array(b.B[d]) - B) < tol
        @test maximum(abs, Array(b.J[d]) - J) < tol
        @test maximum(abs, Array(w.mid.E[d]) - (Array(a.E[d]) + E) / 2) < tol
        @test maximum(abs, Array(w.mid.B[d]) - (Array(a.B[d]) + B) / 2) < tol
    end
    # The certificate must detect edits after the inverse transform.
    fill!(b.J[1], zero(T))
    fill!(s.status, 0)
    altered = defects(s, w, a, b, h, c2)
    @test altered[1] > 0.02
    @test abs(altered[1] - h * (1 / 8 + e[1] / 4 + 1 / k2)) < tol
    @test altered[5] > 0.005
    copyto!(b.rho, T.(y ./ 8 .+ 1 / 16))
    fill!(s.status, 0)
    X._cpem_solve!(s, w, a, b, h, c2)
    mismatch = defects(s, w, a, b, h, c2)
    @test mismatch[3] > 0.06 && mismatch[5] > 0.06
    fill!(b.Jraw[2], T(Inf))
    fill!(s.status, 0)
    X._cpem_solve!(s, w, a, b, h, c2)
    @test_throws ArgumentError defects(s, w, a, b, h, c2)
end
# Isolate the arithmetic following the inverse transform. Every balance
# except div B contains a small opening term that rounds away in a sum.
function endpoint_bounds(T, sign)
    n = (3,)
    s, w, a, b = setup(n, T)
    small = sign * 0x1p-54
    for v in (a.E..., a.B..., a.rho)
        fill!(v, T(small))
    end
    for v in (b.E..., b.B..., b.rho)
        fill!(v, T(-sign))
    end
    foreach(v -> fill!(v, zero(T)), b.J)
    data = zeros(ComplexF64, 3, 9)
    data[:, 1:3] .= -3 * sign
    data[:, 4:6] .= 3 * sign
    data[:, 7] .= 3 * small
    data[:, 9] .= 3 * sign
    copyto!(w.output, data)
    fill!(s.status, 0)
    X._ch_enqueue!(
        s,
        "spectral endpoint arithmetic",
        X._cpem_defects!,
        3,
        a.E,
        a.B,
        a.rho,
        b.E,
        b.B,
        b.J,
        b.rho,
        w.output,
        1.0,
        1.0,
    )
    CUDA.synchronize()
    record = Array(s.status)
    X._ch_check_status(record, "spectral endpoint arithmetic")
    expected = [abs(small), abs(small), nextfloat(1.0), 0.0, abs(small)]
    @test reinterpret(Float64, record[5:9]) == expected
end
@testset "Directed endpoint bounds $T, sign $sign" for T in (Float32, Float64), sign in (-1, 1)
    endpoint_bounds(T, sign)
end
@testset "Three-component implicit Maxwell block on $n, $T" for n in ((9,), (9, 7), (9, 7, 5)),
    T in (Float32, Float64)

    wave(n, T)
end

# Opposite stationary unit charges make two independent FFTs insensitive
# to the changing pair. The charge rate in the latter pair is exactly
# (+1,-1), so the nonzero longitudinal current is known analytically.
@testset "Resolve a changing charge beside a larger static pair in $T" for T in (Float32, Float64)
    n = 9
    s, w, a, b = setup((n,), T)
    h = 2.0^-65
    for field in (a.E..., a.B..., b.Jraw...)
        fill!(field, zero(T))
    end
    r = zeros(T, n)
    r[1], r[2] = 1, -1
    copyto!(a.rho, r)
    r[3], r[4] = h, -h
    copyto!(b.rho, r)
    fill!(s.status, 0)
    X._cpem_solve!(s, w, a, b, h, 4.0)
    CUDA.synchronize()
    X._ch_check_status(Array(s.status), "two charge scales")
    part(p) = sum(m -> sinpi(2m * p / n) / m, 1:(n÷2))
    j = [2 * (part(i - 4) - part(i - 3)) / n for i = 1:n]
    current = Array(b.J[1])
    error = maximum(abs, current .- j)
    @test maximum(abs, j) > 1 / 4
    @test error <= 64eps(T)
    @test all(f -> all(iszero, Array(f)), b.J[2:3])
end
