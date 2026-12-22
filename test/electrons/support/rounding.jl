# References for results that are rounded once.
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

"Evaluate `f` with many more digits than the stored numbers have."
exactly(f) = setprecision(f, BigFloat, 4000)

"The error of `value` in units of the last digit of the rounded number `exact`."
function ulps(value::T, exact) where {T}
    rounded = T(exact)
    iszero(rounded) || !isfinite(rounded) || return Float64(abs(big(value) - exact) / eps(rounded))
    return value == rounded ? 0.0 : Inf
end

"The energy of electrons with the densities `n` in cells of the size `dx`, and its exact value."
function energies(n::Vector{T}, closure, dx::T...) where {T}
    cells = ntuple(d -> d == 1 ? length(n) : 1, length(dx))
    g = FourierGrid(cells, cells .* dx)
    exact = exactly(() -> prod(big, g.dx) * integrand(closure, big.(filter(>(0), n))))
    return electron_internal_energy(reshape(n, cells), closure, g), exact
end
integrand(c::IsothermalElectrons, n) = big(c.Te) * sum(n .* log.(n); init = big(0.0))
function integrand(c::PolytropicElectrons, n)
    c.γ == 1 && return big(c.pe0) / big(c.n0) * sum(n .* log.(n); init = big(0.0))
    return big(c.pe0) * sum((n ./ big(c.n0)) .^ big(c.γ); init = big(0.0)) / (big(c.γ) - 1)
end
