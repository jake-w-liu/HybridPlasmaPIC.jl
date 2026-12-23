# Exact solution of positive definite rational systems by p-adic lifting
# (Dixon 1982).
#
# One sparse factor modulo a word-size prime yields the solution digit by digit
# in base p. The residual stays near the size of the original integers, whereas
# the numbers in exact elimination or conjugate gradients grow at every step.
# Every accepted solution satisfies the original rational rows exactly.

const _ExactQ = Rational{BigInt}
# Products of two residues stay below 2^62, so one more residue fits in UInt64.
const _EXACT_LIFT_PRIME = 2^31 - 1
const _ExactIntegerRows = Vector{Vector{Pair{Int,BigInt}}}

# L D Lᵀ modulo `prime`. Column k eliminates unknown `order[k]`, and
# `columns[k]` lists the unknowns below its pivot with their multipliers.
struct _ExactModularFactor
    prime::UInt64
    order::Vector{Int}
    inverse_pivots::Vector{UInt64}
    columns::Vector{Vector{Pair{Int,UInt64}}}

    function _ExactModularFactor(
        prime::UInt64,
        order::Vector{Int},
        inverse_pivots::Vector{UInt64},
        columns::Vector{Vector{Pair{Int,UInt64}}},
    )
        return new(prime, order, inverse_pivots, columns)
    end
end

struct _ExactLinearBlock
    unknowns::Vector{Int}
    rows::_ExactIntegerRows
    scale::BigInt
    factor::_ExactModularFactor

    function _ExactLinearBlock(
        unknowns::Vector{Int},
        rows::_ExactIntegerRows,
        scale::BigInt,
        factor::_ExactModularFactor,
    )
        return new(unknowns, rows, scale, factor)
    end
end

# Independent blocks of a symmetric positive definite matrix. `rows[i]` maps
# columns to values, and an empty row marks an unknown that is held at zero.
function _exact_linear_blocks(rows::Vector{Dict{Int,_ExactQ}})
    blocks = _ExactLinearBlock[]
    visited = falses(length(rows))
    for start in eachindex(rows)
        (visited[start] || isempty(rows[start])) && continue
        unknowns = [start]
        visited[start] = true
        for i in unknowns, j in keys(rows[i])
            visited[j] && continue
            visited[j] = true
            push!(unknowns, j)
        end
        push!(blocks, _exact_linear_block(rows, sort!(unknowns)))
    end
    return blocks
end

function _exact_linear_block(rows::Vector{Dict{Int,_ExactQ}}, unknowns::Vector{Int})
    column = Dict(j => k for (k, j) in enumerate(unknowns))
    for i in unknowns
        get(rows[i], i, zero(_ExactQ)) > 0 ||
            throw(ArgumentError("exact linear system needs a positive diagonal"))
        all(((j, value),) -> get(rows[j], i, nothing) == value, rows[i]) ||
            throw(ArgumentError("exact linear system must be symmetric"))
    end
    # One scale for the whole block keeps its integer matrix symmetric.
    scale = lcm([denominator(value) for i in unknowns for value in values(rows[i])])
    integer_rows = map(unknowns) do i
        row = [column[j] => numerator(scale * value) for (j, value) in rows[i]]
        return sort!(row; by = first)
    end
    # The leading minors of a positive definite matrix are nonzero. Each has at
    # most `bits` bits and so at most bits/30 prime divisors above 2^30. A
    # matrix that fails with more primes than that has a zero minor.
    bits = sum(_exact_row_bits, integer_rows)
    prime = _EXACT_LIFT_PRIME
    for _ = 0:(length(unknowns)*cld(bits, 30))
        factor = _exact_modular_factor(integer_rows, UInt64(prime))
        factor === nothing || return _ExactLinearBlock(unknowns, integer_rows, scale, factor)
        prime = _exact_previous_prime(prime)
    end
    throw(ArgumentError("exact linear system is not positive definite"))
end

_exact_row_bits(row) = ndigits(sum(abs ∘ last, row); base = 2)

function _exact_previous_prime(value::Int)
    candidate = value - 2
    while candidate > 2^30
        all(d -> !iszero(rem(candidate, d)), 3:2:isqrt(candidate)) && return candidate
        candidate -= 2
    end
    throw(ArgumentError("exact linear system is singular modulo every lifting prime"))
end

# Eliminate the unknown with the fewest remaining neighbours first. Return
# `nothing` when a pivot vanishes modulo `p`.
function _exact_modular_factor(rows::_ExactIntegerRows, p::UInt64)
    n = length(rows)
    remaining = [Dict{Int,UInt64}(j => mod(value, p) for (j, value) in row) for row in rows]
    active = trues(n)
    order, inverse_pivots = Int[], UInt64[]
    columns = Vector{Pair{Int,UInt64}}[]
    for _ = 1:n
        c = argmin(i -> active[i] ? length(remaining[i]) : typemax(Int), 1:n)
        row = remaining[c]
        pivot = pop!(row, c)
        iszero(pivot) && return nothing
        inverse = UInt64(invmod(Int(pivot), Int(p)))
        column = [i => value * inverse % p for (i, value) in row]
        for (i, multiplier) in column
            target = remaining[i]
            delete!(target, c)
            negative = iszero(multiplier) ? multiplier : p - multiplier
            for (j, value) in row
                target[j] = (get(target, j, zero(UInt64)) + negative * value) % p
            end
        end
        active[c] = false
        remaining[c] = Dict{Int,UInt64}()
        push!(order, c)
        push!(inverse_pivots, inverse)
        push!(columns, column)
    end
    return _ExactModularFactor(p, order, inverse_pivots, columns)
end

# Replace the residues `x` by the solution modulo the factor's prime.
function _exact_modular_solve!(x::Vector{UInt64}, factor::_ExactModularFactor)
    (; prime, order, inverse_pivots, columns) = factor
    for (k, c) in enumerate(order)
        value = x[c]
        iszero(value) && continue
        for (i, multiplier) in columns[k]
            x[i] = (x[i] + (prime - value) * multiplier) % prime
        end
    end
    for k in reverse(eachindex(order))
        value = x[order[k]] * inverse_pivots[k] % prime
        for (i, multiplier) in columns[k]
            value = (value + (prime - x[i]) * multiplier) % prime
        end
        x[order[k]] = value
    end
    return x
end

# The fraction of smallest size with this residue, or `nothing` if none fits.
function _exact_reconstruct(residue::BigInt, modulus::BigInt)
    bound = isqrt(modulus >> 1)
    r0, r1 = modulus, mod(residue, modulus)
    t0, t1 = zero(BigInt), one(BigInt)
    while r1 > bound
        quotient, remainder = divrem(r0, r1)
        r0, r1 = r1, remainder
        t0, t1 = t1, t0 - quotient * t1
    end
    (abs(t1) > bound || !isone(gcd(r1, t1))) && return nothing
    return r1 // t1
end

function _exact_candidate(lifted::Vector{BigInt}, modulus::BigInt)
    result = Vector{_ExactQ}(undef, length(lifted))
    # Entries share most of their denominator, so later ones need few steps.
    common = one(BigInt)
    for i in eachindex(lifted)
        value = _exact_reconstruct(lifted[i] * common, modulus)
        value === nothing && return nothing
        result[i] = value / common
        common = lcm(common, denominator(result[i]))
    end
    return result
end

# Integer entries avoid one rational reduction per matrix value.
function _exact_rows_hold(rows::_ExactIntegerRows, solution::Vector{_ExactQ}, load::Vector{BigInt})
    scaled, common = _common_integers(solution)
    return all(eachindex(rows)) do i
        sum(value * scaled[j] for (j, value) in rows[i]) == common * load[i]
    end
end

function _exact_block_solve!(
    solution::Vector{_ExactQ},
    block::_ExactLinearBlock,
    rhs::Vector{_ExactQ},
)
    (; unknowns, rows, scale, factor) = block
    prime = factor.prime
    scaled = [scale * rhs[i] for i in unknowns]
    if all(iszero, scaled)
        solution[unknowns] .= zero(_ExactQ)
        return solution
    end
    load, common = _common_integers(scaled)
    # Cramer's rule bounds each numerator and denominator by these row sums.
    bits = sum(_exact_row_bits, rows) + ndigits(sum(abs, load); base = 2)
    limit = cld(2 * bits + 2, 30)

    n = length(unknowns)
    mpz = Base.GMP.MPZ
    # These integers are changed in place, so each entry is its own object.
    residual, digit = map(mpz.set, load), Vector{UInt64}(undef, n)
    lifted, modulus = [BigInt(0) for _ = 1:n], BigInt(1)
    divisor, product = BigInt(prime), BigInt(0)
    attempt = min(8, limit)
    for count = 1:limit
        for i = 1:n
            mpz.fdiv_r!(product, residual[i], divisor)
            digit[i] = product % UInt64
        end
        _exact_modular_solve!(digit, factor)
        for i = 1:n
            mpz.mul_ui!(product, modulus, digit[i])
            mpz.add!(lifted[i], product)
            for (j, value) in rows[i]
                mpz.mul_ui!(product, value, digit[j])
                mpz.sub!(residual[i], product)
            end
            # The digits solve the rows modulo the prime, so it divides the residual.
            mpz.tdiv_q!(residual[i], divisor)
        end
        mpz.mul!(modulus, divisor)
        candidate = if all(iszero, residual)
            map(_ExactQ, lifted)
        elseif count == attempt
            attempt = min(limit, cld(3 * attempt, 2))
            _exact_candidate(lifted, modulus)
        else
            nothing
        end
        if candidate !== nothing && _exact_rows_hold(rows, candidate, load)
            for (k, i) in enumerate(unknowns)
                solution[i] = candidate[k] / common
            end
            return solution
        end
    end
    throw(ArgumentError("exact linear solve did not satisfy its original rows"))
end

# Entries of `rhs` on unknowns held at zero are ignored.
function _exact_linear_solve(blocks::Vector{_ExactLinearBlock}, rhs::Vector{_ExactQ})
    solution = fill(zero(_ExactQ), length(rhs))
    for block in blocks
        _exact_block_solve!(solution, block, rhs)
    end
    return solution
end
