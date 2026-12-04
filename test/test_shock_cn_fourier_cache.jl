module ShockCNFourierCacheTests
using HybridPlasmaPIC, LinearAlgebra, Test
const H = HybridPlasmaPIC

# The dense Fourier-series and SBP/curl references are copied from
# test_shock_cn.jl; neither uses the production FFTs.
function periodic_matrix(n, length, ::Type{T}, ::Type{R} = Float64) where {T,R}
    D = zeros(R, n, n)
    for i = 0:n-1, j = 0:n-1, mode = 0:n-1
        signed_mode = mode <= n ÷ 2 ? mode : mode - n
        k = iseven(n) && mode == n ÷ 2 ? 0.0 : R(T(2π) * signed_mode / length)
        D[i+1, j+1] += real(im * k * cis(R(2) * R(π) * mode * (i - j) / n)) / n
    end
    return D
end

eye(n) = Matrix{Float64}(I, n, n)

function independent_operator(sh; R = Float64)
    nx, ny, nz = sh.nx, sh.ny, sh.nz
    N = nx * ny * nz
    T = eltype(sh.B[1])
    dx = R(sh.sbp.dx)
    dx1 = zeros(R, nx, nx)
    dx1[1, 1] = -1 / dx
    dx1[1, 2] = 1 / dx
    dx1[nx, nx-1] = -1 / dx
    dx1[nx, nx] = 1 / dx
    for i = 2:nx-1
        dx1[i, i-1] = -1 / (2dx)
        dx1[i, i+1] = 1 / (2dx)
    end
    eyeR(n) = Matrix{R}(I, n, n)
    Dx = kron(eyeR(nz), eyeR(ny), dx1)
    Dy = kron(eyeR(nz), periodic_matrix(ny, sh.Ly, T, R), eyeR(nx))
    Dz = kron(periodic_matrix(nz, sh.Lz, T, R), eyeR(ny), eyeR(nx))
    Z = zeros(R, N, N)
    C = [Z -Dz Dy; Dz Z -Dx; -Dy Dx Z]
    ux, uy, uz = map(u -> Diagonal(R.(vec(u))), sh.u)
    crossu = [Z -uz uy; uz Z -ux; -uy ux Z]
    A = C * crossu - R(sh.η) * C * C
    b = zeros(R, 3N)
    damping = R(sh.τ) / R(sh.sbp.H[nx])
    for k = 1:nz, j = 1:ny
        index = nx + (j - 1) * nx + (k - 1) * nx * ny
        for c = 0:2
            A[c*N+index, c*N+index] -= damping
        end
        b[2N+index] = damping * R(sh.B0)
    end
    return A, b
end

flatten(fields) = vcat(map(x -> Float64.(vec(x)), fields)...)
same(sh, ps, a, b) = H._shock3d_restart_bitmatch(sh, ps, a, b)

function filled_shock(::Type{T}, dims) where {T}
    sh = PerpShock3D(dims..., T(3), T(4), T(5); η = T(0.1), τ = T(0.2))
    for i in eachindex(sh.n), c = 1:3
        sh.B[c][i] = T(sin(i + 0.3c))
        sh.u[c][i] = T(0.1cos(2i + c))
    end
    return sh
end

function diffusion_shock(::Type{T}) where {T}
    sh = PerpShock3D(3, 5, 3, T(2), T(2π), T(2π); η = T(1), τ = 0, B0 = T(0.5), Te = zero(T))
    for k = 1:sh.nz, j = 1:sh.ny, i = 1:sh.nx
        sh.B[3][i, j, k] = T(0.5) + T(0.125) * cos(T(2π) * T(j - 1) / T(sh.ny))
    end
    return sh
end

function public_fixture(::Type{T}) where {T}
    sh = PerpShock3D(3, 5, 3, T(2), T(2π), T(2π); η = T(0.1), τ = T(0.2), B0 = T(0.5), Te = 0)
    for k = 1:sh.nz, j = 1:sh.ny, i = 1:sh.nx
        sh.B[3][i, j, k] = T(0.5) + T(0.125) * cos(T(2π) * T(j - 1) / T(sh.ny))
        sh.u[1][i, j, k] = T(0.1) * T(i)
        sh.u[2][i, j, k] = T(0.25) * sin(T(j))
        sh.u[3][i, j, k] = T(0.1) * cos(T(k))
        sh.B[1][i, j, k] = T(0.1) * sin(T(j + k))
        sh.B[2][i, j, k] = T(0.1) * cos(T(i + k))
    end
    ps = ParticleSet{3,T}(4)
    ps.x[1] .= T[0.01, 0.7, 1.4, 1.99]
    ps.x[2] .= T[0.2, 0.4, 1.2, 2.4]
    ps.x[3] .= T[0.3, 1.1, 2.1, 3.1]
    ps.v[1] .= T[-1, 0.2, -0.3, 1]
    ps.v[2] .= T[0.3, 0.4, 0.5, 0.6]
    ps.weight .= T[0.3, 0.7, 1.1, 0.9]
    ps.tag .= UInt32[1, 3, 7, 9]
    init_shock3d!(sh, ps)
    return sh, ps
end

field_vector(sh) = vcat(map(vec, sh.B)...)

@testset "cached CN Fourier derivative matches dense series and legacy" begin
    for T in (Float32, Float64), dims in ((3, 5, 3), (4, 4, 2), (3, 1, 6), (5, 6, 1))
        sh = filled_shock(T, dims)
        cache = H._ShockCNFourier(T, size(sh.n))
        H._refresh_shock_cn_fourier!(cache, sh)
        @test cache.lengths == [sh.Ly, sh.Lz]
        nx, ny, nz = dims
        Dy = kron(eye(nz), periodic_matrix(ny, sh.Ly, T), eye(nx))
        Dz = kron(periodic_matrix(nz, sh.Lz, T), eye(ny), eye(nx))
        for f in sh.B, (d, L, D) in ((2, sh.Ly, Dy), (3, sh.Lz, Dz))
            cached = fill(T(NaN), size(f))
            legacy = similar(f)
            @test H._fourier_d!(cached, f, L, d, cache) === cached
            H._fourier_d!(legacy, f, L, d)
            input = Float64.(vec(f))
            scale = max(opnorm(D, Inf) * norm(input, Inf), 1.0)
            @test norm(Float64.(vec(cached)) - D * input, Inf) <= 50eps(T) * scale
            @test norm(Float64.(vec(cached)) - Float64.(vec(legacy)), Inf) <= 8eps(T) * scale
        end
        @test_throws ArgumentError H._fourier_d!(similar(sh.n), sh.n, sh.Ly, 1, cache)
    end
end

@testset "cached CN operator equals the dense trapezoid matrix" begin
    for T in (Float32, Float64), dims in ((3, 1, 1), (4, 4, 2), (3, 2, 5))
        sh = filled_shock(T, dims)
        ws = ShockCNWorkspace(sh)
        H._refresh_shock_cn_fourier!(ws.fourier, sh)
        A, _ = independent_operator(sh)
        h = T(0.35)
        op = H._ShockCNOperator(sh, h, ws.fourier)
        x = field_vector(sh)
        @test size(op) == (length(x), length(x))
        out = fill(T(NaN), length(x))
        @test mul!(out, op, x) === out
        # The SAT target of the operator is zero; its forcing lives in the CN rhs.
        input = Float64.(x)
        Ax = A * input
        expected = input - Float64(h) * Ax
        scale = max(1.0, norm(input, Inf) + Float64(h) * norm(Ax, Inf))
        @test norm(Float64.(out) - expected, Inf) <= 300eps(T) * scale
    end
end

function operator_bytes(out, op, x)
    mul!(out, op, x)
    return @allocated mul!(out, op, x)
end

function legacy_rhs_bytes(K, Bt, sh)
    target = zero(eltype(sh.n))
    H._b_rhs3d!(K, Bt, sh, target)
    return @allocated H._b_rhs3d!(K, Bt, sh, target)
end

@testset "cached CN operator removes per-derivative FFT buffers" begin
    for T in (Float32, Float64)
        sh = filled_shock(T, (6, 8, 8))
        ws = ShockCNWorkspace(sh)
        H._refresh_shock_cn_fourier!(ws.fourier, sh)
        op = H._ShockCNOperator(sh, T(0.25), ws.fourier)
        x = field_vector(sh)
        out = similar(x)
        buffer = sizeof(Complex{T}) * length(sh.n)
        @test operator_bytes(out, op, x) < buffer
        # Discriminator: the uncached operator allocates one spectrum per
        # derivative, eight per right-hand side, besides its FFT plans.
        K = map(similar, sh.B)
        @test legacy_rhs_bytes(K, sh.B, sh) >= 8buffer
    end
end

function reference_public_step!(sh, ws, dt)
    T = eltype(sh.n)
    ps = ParticleSet{3,T}(0)
    init_shock3d!(sh, ps)
    @test all(iszero, flatten(sh.u))
    A, b = independent_operator(sh)
    before = flatten(sh.B)
    h = Float64(T(dt))
    lhs = I - (h / 2) * A
    rhs = (I + (h / 2) * A) * before + h * b
    reference = lhs \ rhs
    other, more = deepcopy(sh), deepcopy(ps)
    step_shock3d!(sh, ps, T(dt); NB = 1, field_method = :cn, cn_workspace = ws)
    step_shock3d!(other, more, T(dt); NB = 1, field_method = :cn)
    @test same(sh, ps, other, more)
    observed = flatten(sh.B)
    @test norm(observed - reference, Inf) <= 1000eps(T) * max(norm(reference, Inf), 1.0)
    return sh
end

function set_transverse_lengths!(sh, Ly, Lz)
    T = eltype(sh.n)
    sh.Ly = T(Ly)
    sh.Lz = T(Lz)
    sh.dy = sh.Ly / sh.ny
    sh.dz = sh.Lz / sh.nz
    sh.y .= [(j - 1) * sh.Ly / sh.ny for j = 1:sh.ny]
    sh.z .= [(k - 1) * sh.Lz / sh.nz for k = 1:sh.nz]
    return sh
end

@testset "CN Fourier cache follows transverse period changes" begin
    for T in (Float32, Float64)
        sh = diffusion_shock(T)
        ws = ShockCNWorkspace(sh)
        reference_public_step!(sh, ws, 0.25)
        @test ws.fourier.lengths == [sh.Ly, sh.Lz]
        set_transverse_lengths!(sh, 3, 5)
        reference_public_step!(sh, ws, 0.25)
        @test ws.fourier.lengths == [sh.Ly, sh.Lz]

        # A cache whose recorded period differs from the requested one is stale.
        H._refresh_shock_cn_fourier!(ws.fourier, sh)
        ws.fourier.lengths[1] = 2sh.Ly
        @test_throws ArgumentError H._fourier_d!(similar(sh.n), sh.B[3], sh.Ly, 2, ws.fourier)
        x = field_vector(sh)
        op = H._ShockCNOperator(sh, T(0.1), ws.fourier)
        @test_throws ArgumentError mul!(similar(x), op, x)
        # The public step refreshes the cache before its first operator use.
        set_transverse_lengths!(sh, 2, 4)
        reference_public_step!(sh, ws, 0.25)
        @test ws.fourier.lengths == [sh.Ly, sh.Lz]
    end
end

copied_workspace(sh, ps) = deepcopy(ShockCNWorkspace(sh, ps))

@testset "CN workspace deepcopy owns its Fourier cache" begin
    for T in (Float32, Float64)
        sh, ps = public_fixture(T)
        ws = ShockCNWorkspace(sh, ps)
        ws2 = deepcopy(ws)
        c, c2 = ws.fourier, ws2.fourier
        @test typeof(c2) === typeof(c)
        @test c2.spectrum !== c.spectrum
        @test !Base.mightalias(c2.spectrum, c.spectrum)
        @test all(c2.forward[i] !== c.forward[i] for i = 1:2)
        @test all(c2.inverse[i] !== c.inverse[i] for i = 1:2)
        @test (c2.ky, c2.kz, c2.lengths) == (c.ky, c.kz, c.lengths)
        @test c2.ky !== c.ky && c2.kz !== c.kz && c2.lengths !== c.lengths
        other, more = deepcopy(sh), deepcopy(ps)
        step_shock3d!(sh, ps, T(0.05); NB = 2, field_method = :cn, cn_workspace = ws)
        step_shock3d!(other, more, T(0.05); NB = 2, field_method = :cn, cn_workspace = ws2)
        @test same(sh, ps, other, more)

        # The original of `survivor` is unreachable once the helper returns, and
        # `ws2` is released here; collection must not free plans still in use.
        survivor = copied_workspace(sh, ps)
        c2 = nothing
        ws2 = nothing
        GC.gc(true)
        third, particles = deepcopy(sh), deepcopy(ps)
        step_shock3d!(sh, ps, T(0.05); field_method = :cn, cn_workspace = ws)
        step_shock3d!(third, particles, T(0.05); field_method = :cn, cn_workspace = survivor)
        @test same(sh, ps, third, particles)
        @test all(isfinite, flatten(sh.B))
    end
end

@testset "CN Fourier cache dimension admission" begin
    for T in (Float32, Float64)
        sh = filled_shock(T, (4, 4, 2))
        ps = ParticleSet{3,T}(0)
        init_shock3d!(sh, ps)
        snapshot = deepcopy(sh)
        # Same total size, different transverse layout: only the cache differs.
        transposed = ShockCNWorkspace(filled_shock(T, (4, 2, 4)))
        @test_throws DimensionMismatch H._cn_b3d!(sh, T(0.1); workspace = transposed)
        @test same(sh, ps, snapshot, ps)
        @test_throws DimensionMismatch step_shock3d!(
            sh,
            ps,
            T(0.1);
            field_method = :cn,
            cn_workspace = transposed,
        )
        @test same(sh, ps, snapshot, ps)

        good = ShockCNWorkspace(sh, ps)
        cache = H._ShockCNFourier(T, (4, 2, 4))
        mixed = ShockCNWorkspace{T,typeof(cache)}(
            good.trial,
            good.particles,
            good.solver,
            good.rhs,
            good.guess,
            good.residual,
            cache,
        )
        @test_throws DimensionMismatch step_shock3d!(
            sh,
            ps,
            T(0.1);
            field_method = :cn,
            cn_workspace = mixed,
        )
        @test same(sh, ps, snapshot, ps)
        @test_throws DimensionMismatch H._refresh_shock_cn_fourier!(cache, sh)
        @test_throws DimensionMismatch H._fourier_d!(similar(sh.n), sh.n, sh.Ly, 2, cache)
        resize!(good.fourier.kz, 1)
        @test_throws DimensionMismatch step_shock3d!(
            sh,
            ps,
            T(0.1);
            field_method = :cn,
            cn_workspace = good,
        )
        @test same(sh, ps, snapshot, ps)
        @test_throws ArgumentError H._ShockCNFourier(T, (4, 0, 2))
    end
end

end # module
