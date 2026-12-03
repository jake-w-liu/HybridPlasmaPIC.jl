# Assemble *derived plotting coordinates* from fresh Julia stage tables. This
# postprocessing is never used as an input to an eigenvalue or response solve.
include("io.jl")
include("branch_mesh.jl")

# The pole markers are an ordinal stride of the base 0.05 grid, and the
# normalization is a measured sample on that grid, not an interpolated value.
function base_trace(pulse, alpha, sign)
    trace = filter(r -> r.alpha == alpha && r.sign == sign, pulse)
    expected = range(0.0; step = 0.05, length = 4401)
    length(trace) == length(expected) && all(r.t == t for (r, t) in zip(trace, expected)) ||
        error("wrong, missing or unordered base pulse time for α=$alpha, sign=$sign")
    return trace
end

# Both directions must describe the same principal equilibrium. Joining only
# on U silently substitutes a different normal-temperature spread.
function maxwell_ratios(ret)
    selected = filter(r -> (r.U, r.d, r.alpha, r.c) == (0.65, 0.9, 1, 400), ret)
    ks = principal_tm_mesh()
    sort(getproperty.(selected, :k)) == [-reverse(collect(ks)); collect(ks)] ||
        error("incomplete signed principal Maxwell coordinates")
    rate = Dict(r.k => r.gamma for r in selected)
    return [(; k, tm_ratio = rate[k] / rate[-k]) for k in ks]
end

function panels(root, out)
    readat(group, name) = numeric_rows(joinpath(root, group, name * ".csv"))
    hierarchy = readat("equilibrium", "hierarchy")
    ab = only(r for r in hierarchy if r.p == 2 && r.omega_r > 0)
    dispersion = readat("longitudinal", "dispersion")
    bulk = readat("longitudinal", "bulk")
    controls = readat("longitudinal", "controls")
    ret = readat("maxwell", "tm")
    pulse = readat("pulse", "base")
    fits = readat("pulse", "fits")
    branches = readat("stability", "branches")
    extrema = readat("stability", "extrema")
    length(dispersion) == 120 &&
        length(controls) == 194 &&
        length(bulk) == 144 &&
        length(hierarchy) == 14 &&
        length(ret) == 84 &&
        length(pulse) == 6 * 4401 &&
        length(fits) == 72 &&
        all(r -> r.angle in (60, 75, 90), branches) &&
        length(extrema) == 3 || error("incomplete primary data")
    publish(out) do stage
        surf, vol, alpha_scan, spread, decay, markers, growth = [NamedTuple[] for _ = 1:7]
        for p in filter(r -> r.k > 0, dispersion)
            k = p.k
            m = only(r for r in dispersion if r.k == -k)
            push!(
                surf,
                (;
                    k,
                    split_r = p.omega_r - m.omega_r,
                    split_gamma = p.gamma - m.gamma,
                    asymptote_r = ab.A1_r * k^2 / (2sqrt(2)),
                    asymptote_gamma = ab.A1_i * k^2 / (2sqrt(2)),
                    es_ratio = p.gamma / m.gamma,
                ),
            )
        end
        for p in filter(r -> r.angle == 45 && r.sign == 1, bulk)
            m = only(r for r in bulk if r.K == p.K && r.angle == 45 && r.sign == -1)
            push!(vol, (; p.K, splitting = p.omega_r - m.omega_r, asymptote = p.leading_splitting))
        end
        ratio = maxwell_ratios(ret)
        for p in filter(r -> r.k > 0, controls)
            m = only(
                r for r in controls if r.series == p.series &&
                r.alpha == p.alpha &&
                r.U == p.U &&
                r.d == p.d &&
                r.k == -p.k
            )
            if p.series == 1
                push!(
                    alpha_scan,
                    (;
                        p.alpha,
                        delta_gamma = p.gamma - m.gamma,
                        times_1000 = 1000 * (p.gamma - m.gamma),
                    ),
                )
            else
                push!(spread, (; p.U, p.d, ratio = p.gamma / m.gamma))
            end
        end
        for (alpha, sign) in ((1, 1), (1, -1), (0, 1))
            trace = base_trace(pulse, alpha, sign)
            r0 = only(r for r in trace if r.t == 80)
            scale = hypot(r0.signal_r, r0.signal_i)
            pole = only(
                r for r in fits if r.alpha == alpha &&
                r.sign == sign &&
                r.dt == 0.05 &&
                r.nq == 320 &&
                r.start == 80
            )
            # The paper uses the measured amplitude at t=80, not the fitted
            # envelope. Symbols are *predicted* using the independently solved pole.
            for (i, r) in enumerate(filter(r -> 80 <= r.t <= 200, trace))
                lag = r.t - 80
                push!(
                    decay,
                    (; alpha, sign, lag, amplitude = hypot(r.signal_r, r.signal_i) / scale),
                )
                if mod(i - 1, 400) == 0
                    push!(markers, (; alpha, sign, lag, amplitude = exp(-pole.pole_gamma * lag)))
                end
            end
        end
        for a in (60, 75, 90)
            # The root count is an output: use the freshly solved damped-side
            # bracket, not a hard-coded number of displayed points.
            path = filter(r -> r.angle == a, branches)
            cut = only(r for r in extrema if r.angle == a)
            expected = branch_mesh(a)
            3 <= length(path) <= length(expected) &&
                getproperty.(path, :K) == expected[1:length(path)] &&
                all(r -> r.growth > 0, path[1:end-1]) &&
                last(path).growth < 0 &&
                path[end-1].K == cut.left &&
                path[end].K == cut.right &&
                cut.left < cut.cut < cut.right ||
                error("incomplete growing-to-damped branch for $a degrees")
            for r in path[1:end-1]
                push!(
                    growth,
                    (;
                        angle = a,
                        r.K,
                        growth = r.growth,
                        times_10000 = 1e4 * r.growth,
                        marginal = 0,
                    ),
                )
            end
            push!(
                growth,
                (;
                    angle = a,
                    K = cut.cut,
                    growth = cut.cut_i,
                    times_10000 = 1e4 * cut.cut_i,
                    marginal = 1,
                ),
            )
        end
        for (stem, rs) in (
            ("fig2a_3c_electrostatic", surf),
            ("fig2b_oblique", vol),
            ("fig3b_signal", decay),
            ("fig3b_pole_symbols", markers),
            ("fig3c_maxwell", ratio),
            ("fig4a_alpha", alpha_scan),
            ("fig4b_spread", spread),
            ("fig5a_growth", growth),
        )
            table(joinpath(stage, stem * ".csv"), rs)
        end
        table(
            joinpath(stage, "fig2c_hierarchy.csv"),
            [
                (; degree = Int(2r.p), magnitude = hypot(r.A1_r, r.A1_i), damping = r.A1_i) for
                r in hierarchy if r.omega_r > 0
            ],
        )
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: panels.jl FRESH_STAGE_ROOT NEW_PANEL_OUTPUT")
    panels(ARGS...)
end
