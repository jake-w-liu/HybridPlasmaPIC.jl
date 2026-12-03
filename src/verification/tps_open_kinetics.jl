"""Velocity and orbit response blocks for the normalized, open trapped-source experiment."""
module TPSOpenKinetics

using LinearAlgebra
using SHA: sha256
using ..TPSTrapped: TPSTrapped
using ..TPSOnset: LegendreRule

function _causal(λ::Number)
    s = ComplexF64(λ)::ComplexF64
    isfinite(s) && real(s) > 0 || throw(ArgumentError("finite Re(λ)>0 required"))
    return s
end

# Orthonormal probabilists' Hermites (ny,nz), total degree then increasing ny.
function _gyro(degree::Int, vt::Real, Ω::Real, ky::Real)
    # The eigensolve uses a ComplexF64 streaming matrix. The thermal and gyro
    # coefficients can still be evaluated at input precision before storage.
    ky64 = Float64(ky)::Float64
    isfinite(Float64(vt)) && isfinite(Float64(Ω)) && isfinite(ky64) ||
        throw(ArgumentError("unrepresentable gyro parameters"))
    degree >= 1 || throw(ArgumentError("perpendicular basis must retain both currents"))
    basis = [(y, k - y) for k = 0:degree for y = 0:k]
    idx = Dict(b => j for (j, b) in enumerate(basis))
    ay = zeros(length(basis), length(basis))
    g = zero(ay)
    for (j, (y, z)) in enumerate(basis)
        if y + z < degree
            i = idx[(y + 1, z)]
            ay[i, j] = ay[j, i] = vt * sqrt(y + 1)
        end
        if z > 0
            i = idx[(y + 1, z - 1)]
            g[i, j] = Ω * sqrt((y + 1) * z)
            g[j, i] = -g[i, j]
        end
    end
    streaming = im * ky64 * ay + g
    modes = eigen(Hermitian(-im * streaming))
    selectors = [idx[(0, 0)], idx[(1, 0)], idx[(0, 1)]]
    return (; streaming, modes, selectors, vertices = modes.vectors[selectors, :])
end

struct ColdCore
    n::Int
    d::Int
    nx::Int
    parity::Int
    diagonal::Vector{Matrix{Float64}}
    lower::Matrix{ComplexF64}
    upper::Matrix{ComplexF64}
    densityroot::Vector{Matrix{Float64}}
    mirror::Vector{Float64}
    left::Matrix{Float64}
    right::Matrix{Float64}
    absv::Matrix{Float64}
    rates::Vector{Float64}
    frequencies::Vector{Float64}
    vertices::Matrix{ComplexF64}

    function ColdCore(
        n,
        d,
        nx,
        parity,
        diagonal::Vector{Matrix{Float64}},
        lower,
        upper,
        densityroot::Vector{Matrix{Float64}},
        mirror,
        left,
        right,
        absv,
        rates,
        frequencies,
        vertices,
    )
        return new(
            n,
            d,
            nx,
            parity,
            diagonal,
            lower,
            upper,
            densityroot,
            mirror,
            left,
            right,
            absv,
            rates,
            frequencies,
            vertices,
        )
    end
end

"""
Construct the localized Maxwellian's frequency-independent weighted Hermite–DG
operator with open (zero incoming) kinetic traces. Length in c/ωp, vt in c.
`parity=±1` restricts the phase-space response to the named reflection sector;
0 retains the whole interval. This is not the ambient plateau/passing population.
"""
function cold_core(;
    n::Int = 32,
    degree::Int = 7,
    length::Real = 32.0,
    nx::Int = 48,
    perpendicular_degree::Int = 2,
    omega_c = 1.5,
    ky = 0.35,
    closure_strength = 2.0,
    closure_order::Int = 8,
    parity::Int = 0,
    source::TPSTrapped.Source = TPSTrapped.reference_source(),
)
    # Check the stored precision's range without rounding the DG coordinate arithmetic.
    n >= 1 && degree >= 0 && 0 < Float64(length) < Inf && nx >= 2 && iseven(nx) ||
        throw(ArgumentError("invalid DG mesh or parallel Hermite order"))
    isfinite(omega_c) &&
        isfinite(ky) &&
        isfinite(closure_strength) &&
        closure_strength >= 0 &&
        closure_order >= 1 || throw(ArgumentError("invalid guide field, ky or Hermite closure"))
    parity in (-1, 0, 1) && (parity == 0 || iseven(n)) ||
        throw(ArgumentError("invalid reflection sector/mesh"))
    vt = TPSTrapped.VT
    dx = length / n
    d = degree + 1
    gyro = _gyro(perpendicular_degree, vt, omega_c, ky)
    quad = LegendreRule(max(16, 2degree + 8))
    z = quad.x
    right = sqrt.((2 .* (0:degree) .+ 1) ./ dx)
    left = right .* (-1.0) .^ (0:degree)
    basis = _legendre(z, d) .* transpose(right)
    volume = [i > j && isodd(i - j) ? 2right[i] * right[j] : 0.0 for i = 1:d, j = 1:d]
    central = [
        (right[i] * conj(right[j]) - left[i] * conj(left[j])) / 2 - volume[i, j] for i = 1:d,
        j = 1:d
    ]
    penalty = [(right[i] * conj(right[j]) + left[i] * conj(left[j])) / 2 for i = 1:d, j = 1:d]
    off = vt * sqrt.(1:nx-1)
    velocity = SymTridiagonal(zeros(nx), off)
    ve = eigen(velocity)
    absv = ve.vectors * Diagonal(abs.(ve.values)) * ve.vectors'
    for i = 1:nx, j = 1:nx
        isodd(i - j) && (absv[i, j] = 0.0) # |V| commutes with parallel Hermite parity
    end
    V = Matrix(velocity)
    force = (triu(V) - tril(V)) / 2
    rates = closure_strength .* ((0:nx-1) ./ (nx - 1)) .^ closure_order
    common = kron(V, central) + kron(absv, penalty) + Diagonal(repeat(rates; inner = d))
    upper_face = [right[i] * conj(left[j]) for i = 1:d, j = 1:d]
    lower_face = [left[i] * conj(right[j]) for i = 1:d, j = 1:d]
    upper = kron((V - absv) / 2, upper_face)
    lower = kron(-(V + absv) / 2, lower_face)
    diag = Matrix{Float64}[]
    roots = Matrix{Float64}[]
    for c = 1:n
        x = -length / 2 .+ ((c - 0.5) .+ z ./ 2) .* dx
        potential = TPSTrapped.potential.(Ref(source), x)
        μ = sqrt(source.core_density) .* exp.((first.(potential) .- TPSTrapped.PHI0) ./ 2)
        weighted(f) = basis' * ((quad.w .* (dx / 2) .* f) .* basis)
        push!(roots, weighted(μ))
        force_weight = weighted(getindex.(potential, 2))
        # The volume block is dense even when the Gram product is structured.
        force_block =
            force_weight isa Matrix ? force_weight : [force_weight[i, j] for i = 1:d, j = 1:d]
        push!(diag, common + kron(force, force_block))
    end
    mirror = [Float64(parity * (-1)^(h + l)) for l = 0:degree, h = 0:nx-1][:]
    if parity != 0 # fold last upper flux across the midplane
        diag[n÷2] += upper * Diagonal(mirror)
    end
    id = Matrix{Float64}(I, nx, nx)
    left_trace = [conj(left[j]) for _ = 1:1, j = 1:d]
    right_trace = [conj(right[j]) for _ = 1:1, j = 1:d]
    return ColdCore(
        n,
        d,
        nx,
        parity,
        diag,
        lower,
        upper,
        roots,
        mirror,
        kron(id, left_trace),
        kron(id, right_trace),
        absv,
        rates,
        gyro.modes.values,
        gyro.vertices,
    )
end

function _cold_shifted_block(diagonal::Matrix{Float64}, shift::T) where {T<:Number}
    size(diagonal, 1) == size(diagonal, 2) ||
        throw(DimensionMismatch("cold diagonal block must be square"))
    S = Base.promote_op(+, ComplexF64, T)
    a = convert(Matrix{S}, complex(diagonal))
    for j in axes(a, 1)
        a[j, j] += shift
    end
    return a
end

# Exact block elimination, one shifted perpendicular channel at a time. Positive
# Hermitian part for Re λ>0 makes every leading principal block nonsingular.
function _sweep!(rhs::Vector{Matrix{ComplexF64}}, c::ColdCore, shift::ComplexF64)
    k = length(rhs)
    factors = Vector{Matrix{ComplexF64}}(undef, k - 1)
    for i = 1:k
        a = _cold_shifted_block(c.diagonal[i], shift)
        if i > 1
            mul!(a, c.lower, factors[i-1], -1.0, 1.0)
            mul!(rhs[i], c.lower, rhs[i-1], -1.0, 1.0)
        end
        lu = lu!(a)
        ldiv!(lu, rhs[i])
        i < k && (factors[i] = ldiv!(lu, copy(c.upper)))
    end
    for i = k-1:-1:1
        mul!(rhs[i], factors[i], rhs[i+1], -1.0, 1.0)
    end
end

"""
Apply the interior cold response at `λ` (exp(λt+i ky y)). Field rows are
(Ex,Ey,Ez[,By,Bz]), each in cell then Legendre order. Returns the three
component current in the same spatial basis, independently for each RHS column.
With `diagnostics=true`, also return per-RHS electric work and its positive
storage, DG jump/face, and high-Hermite absorption terms.
"""
function cold_action(c::ColdCore, λ, F::AbstractVecOrMat; diagnostics = false)
    s = _causal(λ)
    d, n, nx = c.d, c.n, c.nx
    m = n * d
    size(F, 1) in (3m, 5m) && size(F, 2) > 0 && all(isfinite, F) ||
        throw(ArgumentError("invalid DG field"))
    nr = Int(size(F, 2))::Int
    E = reshape(complex(F), Int(size(F, 1))::Int, nr)
    current = zeros(ComplexF64, 3m, nr)
    norm2 = zeros(nr)
    upwind = zeros(nr)
    closure = zeros(nr)
    rows(i, j) = (j-1)*m+(i-1)*d+1:(j-1)*m+i*d
    src = [[c.densityroot[i] * view(E, rows(i, j), :) for j = 1:3] for i = 1:n]
    k = c.parity == 0 ? n : n ÷ 2
    for (q, β) in enumerate(c.frequencies)
        u = [zeros(ComplexF64, nx * d, nr) for _ = 1:k]
        for i = 1:k, j = 1:3
            order = Int(j == 1)
            sl = order*d+1:(order+1)*d
            b = src[i][j]
            if c.parity != 0
                b = (b + c.mirror[sl] .* src[n+1-i][j]) / 2
            end
            u[i][sl, :] .+= conj(c.vertices[j, q]) .* b
        end
        _sweep!(u, c, s + im * β)
        previous = zeros(ComplexF64, nx, nr)
        for i = 1:n
            state = i <= k ? u[i] : c.mirror .* u[n+1-i]
            for j = 1:3
                a = Int(j == 1) * d
                view(current, rows(i, j), :) .+=
                    c.vertices[j, q] .* (c.densityroot[i] * view(state, a+1:a+d, :))
            end
            if diagnostics
                mag = abs2.(state)
                norm2 .+= vec(sum(mag; dims = 1))
                closure .+= vec(transpose(repeat(c.rates; inner = d)) * mag)
                jump = c.left * state - previous
                previous = c.right * state
                upwind .+= vec(real.(sum(conj.(jump) .* (c.absv * jump); dims = 1))) ./ 2
                if i == n
                    upwind .+=
                        vec(real.(sum(conj.(previous) .* (c.absv * previous); dims = 1))) ./ 2
                end
            end
        end
    end
    all(isfinite, current) || error("nonfinite cold current")
    answer = F isa AbstractVector ? vec(current) : current
    diagnostics || return answer
    work = vec(real.(sum(conj.(view(E, 1:3m, :)) .* current; dims = 1)))
    storage = real(s) .* norm2
    return answer, (; work, storage, upwind, closure, residual = work - storage - upwind - closure)
end

include("tps_open_kinetics_exterior.jl")
include("tps_open_kinetics_orbits.jl")
include("tps_open_kinetics_matrix.jl")
include("tps_open_kinetics_geometry.jl")

end
