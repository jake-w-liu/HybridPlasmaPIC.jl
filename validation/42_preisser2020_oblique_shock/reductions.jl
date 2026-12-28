# Scalar validation statistics involve only a few hundred samples per frame.
# Preserve the represented samples and remove the CPU-dependent SIMD sum tree.
function _oblique_scalar_mean(values::AbstractVector{<:Real})
    isempty(values) && throw(ArgumentError("an oblique shock mean needs at least one sample"))
    all(isfinite, values) || throw(ArgumentError("nonfinite oblique shock sample"))
    return Float64(sum(Rational{BigInt}, values) / length(values))
end
