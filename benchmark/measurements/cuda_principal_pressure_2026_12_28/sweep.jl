using Test
function sweep(T, k1, k2, cap)
    R = BigFloat
    bs = NTuple{3,T}[]
    vs = NTuple{3,T}[]
    expected = NTuple{3,T}[]
    for b0 in ((1, 1, 1), (1, 2, 3), (3, -5, 7), (-1, 1, -2)),
        t in (-111, -60, -26),
        sign in (-1, 1),
        axis in ((1, 2, 3), (2, 1, 3), (3, 1, 2), (3, 2, 1), (2, 3, 1), (1, 3, 2)),
        scale in (-75, 0, 75)

        b = T.(b0)
        coeff = R(k2) * sum(abs2, R.(b)) + (R(k1) - R(k2)) * R(b[1])^2
        x = T(-coeff / ((R(k1) - R(k2)) * R(b[1]) * R(b[2])))
        v = (one(T), x, T(sign) * ldexp(one(T), t))
        b = ntuple(i -> ldexp(b[axis[i]], scale), 3)
        v = ntuple(i -> v[axis[i]], 3)
        u = R.(b)
        w = R.(v)
        product = sum(u .* w) / sum(abs2, u)
        raw = @. R(k2) * w + (R(k1) - R(k2)) * u * product
        sigma = cap === :spitzer ? R(2)^R(2.5) : R(1)
        limit = R(2) * sqrt(R(2))
        ref = cap === :none ? raw : raw .* (sigma / (1 + sigma * sqrt(sum(abs2, raw)) / limit))
        push!(bs, b)
        push!(vs, v)
        push!(expected, T.(ref))
    end
    m = length(bs)
    B = ntuple(j -> resident(reshape(T[b[j] for b in bs], m, 1, 1)), 3)
    A = ntuple(j -> resident(reshape(Complex{T}[v[j] for v in vs], m, 1, 1)), 3)
    status = resident(zeros(Int64, 3))
    p, n = resident(fill(T(2), m, 1, 1)), resident(ones(T, m, 1, 1))
    if cap === :none
        CUDA.@cuda threads = 256 blocks = cld(m, 256) cu._cx_tensor_flux!(
            status,
            A,
            B,
            T(k1),
            T(k2),
            one(T),
            m,
        )
    else
        CUDA.@cuda threads = 256 blocks = cld(m, 256) cu._cx_limited_flux!(
            status,
            A,
            B,
            p,
            n,
            Float64(k1),
            Float64(k2),
            1.0,
            1.0,
            cap === :spitzer,
            1.0,
            one(T),
            m,
        )
    end
    result = map(a -> real.(vec(Array(a))), A)
    err = [
        abs(Float64(result[d][i]) - Float64(expected[i][d])) /
        (abs(Float64(expected[i][d])) * eps(T)) for i = 1:m, d = 1:3
    ]
    ix = argmax(err)
    println((
        T = T,
        k1 = k1,
        k2 = k2,
        cap = cap,
        cases = 3m,
        status = Array(status),
        worst_eps = err[ix],
        actual = result[ix[2]][ix[1]],
        target = expected[ix[1]][ix[2]],
        b = bs[ix[1]],
        v = vs[ix[1]],
    ))
    flush(stdout)
    @test iszero(Array(status))
    for i = 1:m, d = 1:3
        @test result[d][i] ≈ expected[i][d] rtol = 96eps(T) atol = 0
    end
end
@testset "Flux contrast sweep" begin
    for T in (Float32, Float64),
        (k, r) in ((3, 1), (1, 2), (2.0^55, 1), (1, 2.0^55)),
        cap in (:none, :constant, :spitzer)

        sweep(T, T(k), T(r), cap)
    end
end
