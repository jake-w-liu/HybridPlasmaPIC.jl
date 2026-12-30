# Iterative solvers of linear systems with a matrix that is known only by its products:
# conjugate gradients for symmetric positive definite matrices and restarted GMRES for others.
# `A` and the preconditioners need `mul!(out, A, x)` for vectors. The solvers stop by the
# residual that the recurrence carries along, so each caller checks the residual of its own rows.

mutable struct _ConjugateGradients{T}
    const x::Vector{T}
    const r::Vector{T}
    const p::Vector{T}
    const Ap::Vector{T}
    # Preconditioned residual, empty without a preconditioner.
    const z::Vector{T}
    iterations::Int
    solved::Bool
    # A direction without positive curvature shows that the matrix is not positive definite.
    curvature_lost::Bool
end

function _ConjugateGradients(::Type{T}, n::Int; preconditioned::Bool = false) where {T}
    vectors = ntuple(_ -> zeros(T, n), 4)
    return _ConjugateGradients{T}(vectors..., zeros(T, preconditioned ? n : 0), 0, false, false)
end

_solver_arrays(s::_ConjugateGradients) = (s.x, s.r, s.p, s.Ap, s.z)

const _CG_SOLVED_STATUS = "residual within tolerance"
_solver_status(s::_ConjugateGradients) =
    s.solved ? _CG_SOLVED_STATUS :
    s.curvature_lost ? "direction without positive curvature" :
    "maximum number of iterations reached"

# Solve A*x = b from x = 0 until the norm sqrt(r'M*r) of the residual is at most
# `atol + rtol` times its first value. `itmax = 0` allows 2n iterations.
function _conjugate_gradients!(
    solver::_ConjugateGradients{T},
    A,
    b::Vector{T};
    M = nothing,
    atol::T,
    rtol::T = zero(T),
    itmax::Int = 0,
) where {T}
    (; x, r, p, Ap) = solver
    z = M === nothing ? r : solver.z
    solver.iterations = 0
    solver.curvature_lost = false
    fill!(x, zero(T))
    copyto!(r, b)
    M === nothing || mul!(z, M, r)
    copyto!(p, z)
    square = BLAS.dot(r, z)
    square >= 0 || throw(ArgumentError("preconditioner is not positive definite"))
    target = atol + rtol * sqrt(square)
    solver.solved = sqrt(square) <= target
    limit = iszero(itmax) ? Base.checked_mul(2, length(b)) : itmax
    direction_square = square
    while !solver.solved && solver.iterations < limit
        mul!(Ap, A, p)
        curvature = BLAS.dot(p, Ap)
        if !(curvature > eps(T) * direction_square)
            solver.curvature_lost = true
            break
        end
        step = square / curvature
        BLAS.axpy!(step, p, x)
        BLAS.axpy!(-step, Ap, r)
        M === nothing || mul!(z, M, r)
        next = BLAS.dot(r, z)
        next >= 0 || throw(ArgumentError("preconditioner is not positive definite"))
        solver.iterations += 1
        solver.solved = sqrt(next) <= target
        ratio = next / square
        direction_square = next + ratio^2 * direction_square
        square = next
        solver.solved || BLAS.axpby!(one(T), z, ratio, p)
    end
    return x
end

mutable struct _RestartedGMRES{T}
    const x::Vector{T}
    # Correction of x by one pass.
    const update::Vector{T}
    const w::Vector{T}
    # Right-preconditioned vector, empty without a preconditioner.
    const p::Vector{T}
    # Orthonormal basis of one pass, whose size is the memory.
    const V::Vector{Vector{T}}
    # The last rows of the preconditioned basis, empty for a preconditioner that is a fixed matrix.
    const Z::Vector{Vector{T}}
    # Rotations, rotated right-hand side and packed triangular factor of the projected matrix.
    const c::Vector{T}
    const s::Vector{T}
    const z::Vector{T}
    const R::Vector{T}
    iterations::Int
end

function _RestartedGMRES(
    ::Type{T},
    n::Int,
    memory::Integer;
    right_preconditioned::Bool = false,
    variable_rows::Int = 0,
    global_rows::Int = n,
) where {T}
    # Every participant must use the same restart width, even on unequal pencils.
    k = Int(min(memory, global_rows))
    return _RestartedGMRES{T}(
        zeros(T, n),
        zeros(T, n),
        zeros(T, n),
        zeros(T, right_preconditioned ? n : 0),
        [zeros(T, n) for _ = 1:k],
        [zeros(T, variable_rows) for _ = 1:(iszero(variable_rows) ? 0 : k)],
        zeros(T, k),
        zeros(T, k),
        zeros(T, k),
        zeros(T, k * (k + 1) ÷ 2),
        0,
    )
end

_gmres_vectors(s::_RestartedGMRES) = (s.x, s.w, s.update, s.V...)
_gmres_arrays(s::_RestartedGMRES) = (_gmres_vectors(s)..., s.Z..., s.c, s.s, s.z, s.R)

function _validate_gmres_layout(
    s::_RestartedGMRES,
    n::Int;
    name = "GMRES",
    right_preconditioned::Bool = false,
    variable_rows::Int = 0,
    global_rows::Int = n,
)
    k = length(s.V)
    1 <= k <= global_rows &&
        length(s.c) == k &&
        length(s.s) == k &&
        length(s.z) == k &&
        length(s.R) == k * (k + 1) ÷ 2 &&
        length(s.p) == (right_preconditioned ? n : 0) &&
        length(s.Z) == (iszero(variable_rows) ? 0 : k) &&
        all(rows -> length(rows) == variable_rows, s.Z) ||
        throw(DimensionMismatch("$name workspace dimensions differ"))
    return nothing
end

# Numbers (c, s, r) with c*a + s*b = r and s*a - c*b = 0, where c^2 + s^2 = 1.
function _symmetric_rotation(a::T, b::T) where {T}
    if iszero(b)
        return (iszero(a) ? one(T) : sign(a)), zero(T), abs(a)
    elseif iszero(a)
        return zero(T), sign(b), abs(b)
    elseif abs(b) > abs(a)
        ratio = a / b
        s = sign(b) / sqrt(one(T) + ratio * ratio)
        return s * ratio, s, b / s
    end
    ratio = b / a
    c = sign(a) / sqrt(one(T) + ratio * ratio)
    return c, c * ratio, a / c
end

# The rows in which a preconditioner is a fixed matrix. The other rows of `out` may hold anything.
_gmres_fixed_rows!(out, N, x) = mul!(out, N, x)

# An operator whose rows are distributed must reduce every inner product and norm.
_gmres_norm(A, x) = BLAS.nrm2(x)
_gmres_dot(A, x, y) = BLAS.dot(x, y)

# Solve A*x = b from `guess`, or from x = 0, until the estimated residual norm is at most `atol`.
# `N` preconditions from the right, so that norm is the one of the original rows. In the last rows
# `N` may be another matrix for each vector, for example an iteration of its own, if the solver was
# made for so many `variable_rows` (Saad, SIAM J. Sci. Comput. 14, 461 (1993)). `tick` runs after
# every iteration.
function _gmres!(
    solver::_RestartedGMRES{T},
    A,
    b::Vector{T},
    guess::Union{Nothing,Vector{T}} = nothing;
    N = I,
    atol::T,
    itmax::Int,
    tick::F = Returns(nothing),
) where {T,F}
    (; x, update, w, p, V, Z, c, s, z, R) = solver
    smallest = eps(T)^(3 // 4)
    solver.iterations = 0
    if guess === nothing
        fill!(x, zero(T))
        copyto!(w, b)
    else
        copyto!(x, guess)
        mul!(w, A, x)
        BLAS.axpby!(one(T), b, -one(T), w)
    end
    residual = _gmres_norm(A, w)
    breakdown = false
    while !(residual <= atol || breakdown || solver.iterations >= itmax)
        if solver.iterations > 0
            mul!(w, A, x)
            BLAS.axpby!(one(T), b, -one(T), w)
            residual = _gmres_norm(A, w)
            iszero(residual) && break
        end
        z[1] = residual
        V[1] .= w ./ residual
        count = offset = 0
        while true
            count += 1
            if N !== I
                mul!(p, N, V[count])
                isempty(Z) || copyto!(Z[count], 1, p, length(p) - length(Z[count]) + 1)
            end
            mul!(w, A, N === I ? V[count] : p)
            # Orthogonalize twice, because rounding spoils the first pass.
            for i = 1:count
                overlap = _gmres_dot(A, V[i], w)
                R[offset+i] = overlap
                BLAS.axpy!(-overlap, V[i], w)
            end
            for i = 1:count
                overlap = _gmres_dot(A, V[i], w)
                R[offset+i] += overlap
                BLAS.axpy!(-overlap, V[i], w)
            end
            height = _gmres_norm(A, w)
            for i = 1:(count-1)
                upper, lower = R[offset+i], R[offset+i+1]
                R[offset+i] = c[i] * upper + s[i] * lower
                R[offset+i+1] = s[i] * upper - c[i] * lower
            end
            c[count], s[count], R[offset+count] = _symmetric_rotation(R[offset+count], height)
            following = s[count] * z[count]
            z[count] *= c[count]
            residual = abs(following)
            offset += count
            solver.iterations += 1
            tick()
            breakdown = height <= smallest
            residual <= atol && break
            (breakdown || count == length(V) || solver.iterations >= itmax) && break
            V[count+1] .= w ./ height
            z[count+1] = following
        end
        # Solve the triangular system in z. Column j of the packed factor has j entries.
        for i = count:-1:1
            position = offset - count + i
            for j = count:-1:(i+1)
                z[i] -= R[position] * z[j]
                position -= j - 1
            end
            z[i] = abs(R[position]) <= smallest ? zero(T) : z[i] / R[position]
        end
        fill!(update, zero(T))
        for i = 1:count
            BLAS.axpy!(z[i], V[i], update)
        end
        if N !== I
            copyto!(p, update)
            _gmres_fixed_rows!(update, N, p)
            if !isempty(Z)
                rows = view(update, (length(update)-length(Z[1])+1):length(update))
                fill!(rows, zero(T))
                for i = 1:count
                    BLAS.axpy!(z[i], Z[i], rows)
                end
            end
        end
        BLAS.axpy!(one(T), update, x)
    end
    return x
end
