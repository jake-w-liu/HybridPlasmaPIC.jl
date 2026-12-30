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
# Each component of Jraw and either charge endpoint can independently
# require a nonzero y correction, even beside a larger uniform current.
@testset "Nearly transverse current in $T" for T in (Float32, Float64)
    n = (5, 3, 3)
    s, w, a, b = setup(n, T)
    h = 1 / 4
    δ = sqrt(eps(T))
    phase(d) = [2π * (I[d] - 1) / n[d] for I in CartesianIndices(n)]
    y = phase(2)
    for source = 1:5
        for v in (a.E..., a.B..., b.Jraw..., a.rho, b.rho)
            fill!(v, zero(T))
        end
        fill!(b.Jraw[2], one(T))
        expected = ones(n)
        if source == 2
            copyto!(b.Jraw[2], T.(1 .+ δ .* cos.(y)))
        elseif source <= 3
            # k = e_source + e_y, so k_y k_source / |k|² = 1/2.
            current = δ .* cos.(phase(source) .+ y)
            copyto!(b.Jraw[source], T.(current))
            expected .-= current ./ 2
        elseif source == 4
            copyto!(a.rho, T.(δ .* sin.(y)))
            copyto!(a.E[2], T.(-δ .* cos.(y)))
            expected .-= (δ / h) .* cos.(y)
        else
            copyto!(b.rho, T.(δ .* sin.(y)))
            expected .+= (δ / h) .* cos.(y)
        end
        fill!(s.status, 0)
        X._cpem_solve!(s, w, a, b, h, 1.0)
        @test maximum(defects(s, w, a, b, h, 1.0)) <= 64eps(T)
        @test maximum(abs, Array(b.J[2]) - expected) <= 64eps(T)
        @test maximum(abs, Array(b.Jraw[2]) - expected) > 64eps(T)
    end
end

# The static longitudinal electric field is -cos(y). The transverse
# current in the same component depends only on x. Only its nonzero
# frequencies receive the implicit wave response.
@testset "Transverse current beside stationary charge in $T" for T in (Float32, Float64)
    n = (3, 3)
    s, w, a, b = setup(n, T)
    for v in (a.E..., a.B..., b.Jraw...)
        fill!(v, zero(T))
    end
    h, c2 = 1 / 4, 4.0
    x = [cospi(2i / 3) for i = 0:2, j = 0:2]
    y = [2π * j / 3 for i = 0:2, j = 0:2]
    ey = 1 / 4 .- cos.(y)
    copyto!(a.E[2], T.(ey))
    copyto!(a.rho, T.(sin.(y)))
    copyto!(b.rho, a.rho)
    copyto!(b.Jraw[2], T.(1 / 2 .+ x))
    fill!(s.status, 0)
    X._cpem_solve!(s, w, a, b, h, c2)
    expected = ey .- h .* (1 / 2 .+ x ./ (1 + h^2 * c2 / 4))
    @test maximum(defects(s, w, a, b, h, c2)) <= 64eps(T)
    @test Array(b.J[2]) == Array(b.Jraw[2])
    @test maximum(abs, Array(b.E[2]) - expected) <= 64eps(T)
end

# Both nonzero modes have |k| = 1. In a stiff solve the curl update
# rounds to the raw current, but the residual transverse field is
# representable and known without subtracting those two terms.
@testset "Stiff transverse response in $T" for T in (Float32, Float64)
    s, w, a, b = setup((3,), T)
    for v in (a.E..., a.B..., b.Jraw..., a.rho, b.rho)
        fill!(v, zero(T))
    end
    current = T[1, -1, 0]
    copyto!(b.Jraw[2], current)
    h, c2 = 1.0, 0x1p64
    fill!(s.status, 0)
    X._cpem_solve!(s, w, a, b, h, c2)
    @test maximum(defects(s, w, a, b, h, c2)) <= 64eps(T)
    @test Array(b.J[2]) == current
    @test maximum(abs, (1 + c2 / 4) .* Array(b.E[2]) + current) <= 64eps(T)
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
# Fix the transformed derivative directly. With a power-of-two curl
# the source cancels exactly against the rounded square in Float64.
@testset "Ampère bound on a represented FFT derivative" begin
    s, w, a, b = setup((5,), Float64)
    for v in (a.E..., a.B..., a.rho, b.E..., b.B..., b.rho, b.J...)
        fill!(v, 0.0)
    end
    h, c, curl = 0x1p-40, 1.108, 0x1p48
    tol = 64eps()
    fill!(b.J[2], (c * c) * curl)
    data = zeros(ComplexF64, 5, 9)
    data[:, 2] .= 5curl
    copyto!(w.output, data)
    square = X._cpem_speed_square(c, c * c, tol)
    expected = abs(h * BigFloat(curl) * (BigFloat(c)^2 - BigFloat(c * c)))
    @test expected > tol
    fill!(s.status, 0)
    X._ch_enqueue!(
        s,
        "spectral light speed",
        X._cpem_defects!,
        5,
        a.E,
        a.B,
        a.rho,
        b.E,
        b.B,
        b.J,
        b.rho,
        w.output,
        h,
        square,
    )
    CUDA.synchronize()
    record = Array(s.status)
    X._ch_check_status(record, "spectral light speed")
    @test reinterpret(Float64, record[5]) == expected
    @test all(iszero, record[6:9])
end

@testset "Directed endpoint bounds $T, sign $sign" for T in (Float32, Float64), sign in (-1, 1)
    endpoint_bounds(T, sign)
end
@testset "Three-component implicit Maxwell block on $n, $T" for n in ((9,), (9, 7), (9, 7, 5)),
    T in (Float32, Float64)

    wave(n, T)
end

# The opening charge is h sin(y) and the endpoint is 2 cos(x).
# Every rounded density difference equals the endpoint. The missing
# term requires Jy = -cos(y) after dividing by the step duration.
@testset "Orthogonal charge increments on $n in $T" for n in ((3, 3), (3, 3, 3)),
    T in (Float32, Float64)

    s, w, a, b = setup(n, T)
    h = 0x1p-65
    for v in (a.E..., a.B..., b.Jraw...)
        fill!(v, zero(T))
    end
    phase(d) = [2π * (I[d] - 1) / 3 for I in CartesianIndices(n)]
    initial = T.(h .* sin.(phase(2)))
    final = T.(2 .* cos.(phase(1)))
    jy = -cos.(phase(2))
    @test Float64.(final) - Float64.(initial) == final
    copyto!(a.rho, initial)
    copyto!(b.rho, final)
    copyto!(a.E[2], T.(h .* jy))
    fill!(s.status, 0)
    X._cpem_solve!(s, w, a, b, h, 1.0)
    @test maximum(defects(s, w, a, b, h, 1.0)) <= 64eps(T)
    @test maximum(abs, Array(b.J[2]) - jy) <= 64eps(T)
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
