# Independent check of the *prescribed* seed arrays before interpreting the
# history/reset pair. Not called by the generator. Reconstruct the common
# two-profile envelope from both physical histograms; match each species' own
# modal number and lab momentum, not just total Gauss charge.
include("load.jl")
function check_seeds(standard, positive_history, positive_reset)
    s = load_case(standard, "reference").m
    h = load_case(positive_history, "positive_history").m
    r = load_case(positive_reset, "positive_reset").m
    (s.E == h.E == r.E && s.gb == h.gb == r.gb && s.vb == h.vb == r.vb) ||
        error("electric or prescribed beam perturbations differ")
    for (j, (a, b, c)) in enumerate(zip(s.ss, h.ss, r.ss))
        a.v == b.v == c.v && b.g == c.g || error("paired grids or modes differ")
        lo = min.(b.f, c.f)
        hi = max.(b.f, c.f)
        env = [iszero(hi[i]) ? 0.0 : lo[i] / (1 + lo[i] / hi[i]) for i in eachindex(hi)]
        dv = a.dv
        number = dv * sum(env)
        u = dv * dot(a.v, env) / number
        variance = dv * dot((a.v .- u) .^ 2, env) / number
        number > 0 && variance > 0 || error("degenerate common envelope")
        dn = dv .* vec(sum(a.g; dims = 1))
        dp = dv .* vec(transpose(a.v) * a.g)
        expected = [
            env[i] / number * (dn[k] + (dp[k] - u * dn[k]) * (a.v[i] - u) / variance) for
            i in eachindex(a.v), k in eachindex(dn)
        ]
        ng = maximum(abs, dv .* vec(sum(b.g; dims = 1)) - dn)
        pg = maximum(abs, dv .* vec(transpose(a.v) * b.g) - dp)
        err = maximum(abs, expected - b.g) / maximum(abs, b.g)
        minimum((NL.positivity(b.f, b.g), NL.positivity(c.f, c.g))) >= 0 &&
            err < 2e-11 &&
            max(ng, pg) < 2e-18 || error("unmatched/negative prescribed seed")
        println(
            "species=$j max_density_moment_error=$ng max_lab_momentum_error=$pg max_relative_envelope_error=$err",
        )
    end
    return nothing
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 3 || error("verify_seeds.jl HISTORY_STANDARD HISTORY_POSITIVE RESET_POSITIVE")
    check_seeds(ARGS...)
end
