# The Fourier modes of the numbers on a small grid, as direct sums. The factors of an axis with
# four cells are powers of i, so rational numbers stay exact there. Other axes use a BigFloat.
function transform(f, direction)
    factors = map(size(f)) do n
        n == 4 && return complex.([1, 0, -1, 0], [0, direction, 0, -direction])
        return [cispi(direction * 2 * big(k) / n) for k = 0:n-1]
    end
    at(a, i, j) = a[mod((i - 1) * (j - 1), length(a))+1]
    cells = CartesianIndices(f)
    return [sum(x -> f[x] * prod(map(at, factors, Tuple(x), Tuple(m))), cells) for m in cells]
end
inverse(modes) = real.(transform(modes, 1)) ./ length(modes)
