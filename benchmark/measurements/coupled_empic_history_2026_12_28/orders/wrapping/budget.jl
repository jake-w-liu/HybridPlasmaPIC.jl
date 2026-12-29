# Diagnostic decomposition of the original five-point Case 50 fits.
# Run from a checkout root with HPIC_ORDER_OUTPUT set to the production snapshots.
using LinearAlgebra, Serialization, Statistics
@assert VERSION == v"1.13.5"
BLAS.set_num_threads(1)
@assert Threads.nthreads() == 1
include(joinpath(pwd(), "validation", "50_coupled_error_control", "reference.jl"))
const out = ENV["HPIC_ORDER_OUTPUT"]
const hs = exp2.(-4.0:-1.0:-8.0)
const weights = [0.2, 0.1, 0.0, -0.1, -0.2]
order(e) = dot(weights, log2.(e))
const old = let
    source = joinpath(pwd(), "benchmark", "measurements", "coupled_2026_12_27", "sweeps.tsv")
    Dict(
        (a, parse(Float64, c)) => parse(Float64, d) for
        (a, b, c, d) in split.(readlines(source)[2:end], '	') if b == "step"
    )
end
snapshot(name, h) = deserialize(joinpath(out, "$(name)-$(h).bin"))
function write_rows(filename, rows)
    open(joinpath(out, filename), "w") do io
        println(io, join(keys(first(rows)), '	'))
        for r in rows
            println(io, join(values(r), '	'))
        end
    end
end
function delta(a, b, L)
    x = rem.(a[1] - b[1], collect(L)', RoundNearest)
    (x, a[2] - b[2], a[3] - b[3], a[4] - b[4])
end
nrm(y) = sqrt(sum(v -> sum(abs2, v) / length(v), y))
function make_reference(name, opening)
    line = endswith(name, "ngp")
    n, L, m = line ? ((8,), (1.0,), 8) : ((8, 6), (1.0, 0.75), 16)
    spline = if line
        nothing
    elseif endswith(name, "cic")
        t -> max(0.0, 1 - t)
    elseif endswith(name, "tsc")
        t -> t <= 1 / 2 ? 3 / 4 - t^2 : max(0.0, 3 / 2 - t)^2 / 2
    else
        t -> t <= 1 ? 2 / 3 - t^2 + t^3 / 2 : max(0.0, 2 - t)^3 / 6
    end
    particles =
        [(; q, m = mass, weight = fill(prod(L) / m, m)) for (q, mass) in ((-2.0, 1.0), (2.0, 4.0))]
    grid = _periodic_plasma(particles, n, L, spline; relativistic = !line)
    fine = _continuous_motion(grid, opening, 0.5, 4096)
    coarse = _continuous_motion(grid, opening, 0.5, 2048)
    println((; name, reference_difference = nrm(delta(fine, coarse, L))))
    return grid, fine
end
# Independent dense transforms normalized by node count. Only moving Fourier
# modes are used. P removes the current and E components parallel to k.
function plane_budget(name, h, g, ref)
    (; opening, endpoint, details) = snapshot(name, h)
    @assert details.rejects == 0 && all(row -> row.dt == h, details.rows)
    e = nrm(delta(endpoint, ref, g.L))
    @assert abs(e - old[(name, h)]) < 1e-13
    modes = findall(!iszero, g.inverse)
    omega = sqrt.(sum(abs2, g.k[modes, :], dims = 2))
    D = g.transform[modes, :] / prod(g.n)
    k = g.k[modes, :] ./ omega
    shell = vec(omega .== maximum(omega))
    P(x) = x .- k .* sum(k .* x, dims = 2)
    function waves(E, B)
        TE = P(D * E)
        cross = _cross(k, D * B)
        [(TE .+ cross) (TE .- cross)] ./ 2
    end
    function source(J)
        TJ = P(D * J)
        [TJ TJ] ./ 2
    end
    # Eigenwaves w+ and w- = (P*E +/- khat cross B)/2 have z = +/- i|k|dt.
    z = im * h .* [omega omega omega -omega -omega -omega]
    R = @. 1 + z + z^2 / 2
    unit = R ./ abs.(R)
    exact = exp.(z)
    modal2(x) = 2 / 3 * sum(abs2, x)
    init = waves(opening[3], opening[4])
    measured = viaR = viaUnit = viaExact = init
    worst_low = worst_high = 0.0
    for step in details.rows
        J0, Jbar = source(step.J0), source(step.Jbar)
        # The Euler branch drives the magnetic source term through its curl.
        q = @. -h * (Jbar + z * J0 / 2)
        low = waves(step.lowE, step.lowB)
        high = waves(step.highE, step.highB)
        low_expected = @. (1 + z) * measured - h * J0
        high_expected = @. R * measured + q
        worst_low = max(worst_low, maximum(abs, low - low_expected))
        worst_high = max(worst_high, maximum(abs, high - high_expected))
        viaR = R .* viaR .+ q
        viaUnit = unit .* viaUnit .+ q
        viaExact = exact .* viaExact .+ q
        measured = high
    end
    truth = waves(ref[3], ref[4])
    dn = measured - truth
    gain = viaR - viaUnit
    phase = viaUnit - viaExact
    drive = viaExact - truth
    closure = sqrt(modal2(dn - gain - phase - drive))
    @assert max(worst_low, worst_high, closure) < 5e-13
    residual2 = e^2 - modal2(dn)
    @assert residual2 > 0
    share(x) = (2 / 3) * real(dot(x, dn)) / e^2
    error_with(x) = sqrt(residual2 + modal2(x))
    # Each diagnostic reuses the measured current history. There is no
    # second particle evolution and the Case 50 metric above is unchanged.
    gain_only = error_with(dn - gain)
    transfer = error_with(dn - gain - phase)
    shell_seed = sqrt(modal2((R .^ length(details.rows).*init)[shell, :]))
    shell_end = sqrt(modal2(measured[shell, :]))
    return (;
        name,
        h,
        e,
        first_charge_split = first(details.rows).charge_split,
        min_charge_split = minimum(t -> t.charge_split, details.rows),
        max_norm = maximum(t -> t.norm, details.rows),
        low_residual = worst_low,
        high_residual = worst_high,
        closure,
        shell_seed,
        shell_end,
        shell_error_fraction = modal2(dn[shell, :]) / e^2,
        shell_gain = maximum(abs, R)^length(details.rows),
        gain_rms = sqrt(modal2(gain)),
        phase_rms = sqrt(modal2(phase)),
        drive_rms = sqrt(modal2(drive)),
        gain_fraction = share(gain),
        phase_fraction = share(phase),
        drive_fraction = share(drive),
        remainder_fraction = residual2 / e^2,
        unit_gain_diagnostic = gain_only,
        exact_transfer_diagnostic = transfer,
    )
end
function run_plane(name)
    g, ref = make_reference(name, snapshot(name, first(hs)).opening)
    rows = [plane_budget(name, h, g, ref) for h in hs]
    p = order(getproperty.(rows, :e))
    @assert p > 2.25
    p_unit = order(getproperty.(rows, :unit_gain_diagnostic))
    p_exact = order(getproperty.(rows, :exact_transfer_diagnostic))
    println((;
        name,
        p,
        p_unit,
        p_exact,
        coarse_factor_for_gate = exp2((2.25 - p) / weights[1]),
        gain_fit_term = p - p_unit,
        phase_fit_term = p_unit - p_exact,
    ))
    println(first(rows))
    flush(stdout)
    rows
end
include(joinpath(@__DIR__, "ngp.jl"))
function main()
    println((; VERSION, threads = Threads.nthreads(), blas = BLAS.get_num_threads()))
    planes = vcat(run_plane.(("plane_cic", "plane_tsc", "plane_pcs"))...)
    write_rows("plane_budget.tsv", planes)
    ngp = vcat(run_ngp("line_ngp"), run_ngp("event_line_ngp"))
    write_rows("ngp_budget.tsv", ngp)
    println((; peak = Sys.maxrss()))
end
function decision(name, e)
    p = order(e)
    side = clamp(p, 1.75, 2.25)
    # Positive and negative weights sum to +/- 0.3. With relative changes
    # bounded by eta, the maximum possible shift of the fit is
    # 0.3*log2((1+eta)/(1-eta)). The extremizing signs attain this bound.
    factor = exp2(abs(p - side) / sum(x for x in weights if x > 0))
    eta = (factor - 1) / (factor + 1)
    perturbed = e .* (1 .+ sign(side - p) * eta .* sign.(weights))
    @assert abs(order(perturbed) - side) < 1e-13
    target_coarse = first(e) * exp2((side - p) / first(weights))
    one = copy(e)
    one[1] = target_coarse
    @assert abs(order(one) - side) < 1e-13
    return (; name, p, pass = p == side, eta, coarse = first(e), target_coarse)
end
@time main()
function report_decisions()
    rows = map(("plane_cic", "plane_tsc", "plane_pcs", "line_ngp", "event_line_ngp")) do name
        data = startswith(name, "plane") ? "plane_budget.tsv" : "ngp_budget.tsv"
        table = split.(readlines(joinpath(out, data))[2:end], '	')
        data = [r for r in table if r[1] == name]
        @assert [parse(Float64, r[2]) for r in data] == hs
        entry = decision(name, [parse(Float64, r[3]) for r in data])
        println(entry)
        entry
    end
    write_rows("decisions.tsv", rows)
end
report_decisions()
