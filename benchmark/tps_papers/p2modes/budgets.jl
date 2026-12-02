# Independent postprocessing of generated arrays, no paper data. Modes can have
# unrelated complex gauges: compare work and flux per unit 2U of each mode.
include("generate.jl")

function mode_budget(folder)
    s = TOML.parsefile(joinpath(folder, "mode.toml"))
    s["electrostatic"] && error("Maxwell budget requires EM data")
    n, d = s["grid"] == "coarse" ? (24, 5) : s["grid"] == "fine" ? (32, 7) : error("unknown grid")
    m = n * (d + 1)
    z = complex(s["lambda"]...)
    function loadvec(name, len)
        open(joinpath(folder, "$name.bin")) do io
            v = vec(take_matrix(io, (len, 1)))
            eof(io) || error("trailing data in $name")
            return v
        end
    end
    j = loadvec("current", 3m)
    f = loadvec("field", 5m)
    tangents = (loadvec("left_face", 4), loadvec("right_face", 4))
    b = M.electromagnetic_budget(z, j, tangents, n, d, 32.0)
    b2 = M.electromagnetic_budget(z, j, tangents, n, d, 32.0; order = 24)
    err = norm(b.coefficients - f) / norm(f)
    err < 2e-9 && abs(b2.energy / b.energy - 1) < 2e-10 ||
        error("continuous field quadrature did not resolve the modal state")
    rates = Dict(
        name => -real(dot(view(f, 1:3m), loadvec(name, 3m))) / (4b.energy) for
        name in ("trapped_ambient", "trapped_energetic", "passing", "cold")
    )
    rates["face_flux"] = -b.flux / (2b.energy)
    discrepancy = sum(values(rates)) - real(z)
    # Preserve the finite projection defect; the continuous and DG budgets
    # have distinct energies and currents. Neither is a dispersion relation.
    abs(b.balance) < 2e-8 * max(abs(b.represented_work), 2real(z) * b.energy) ||
        error("pointwise Maxwell identity failed")
    return Dict(
        "growth" => real(z),
        "frequency" => imag(z),
        "rates" => rates,
        "energy" => b.energy,
        "action_residual" => norm(loadvec("residual", 3m)),
        "flux" => b.flux,
        "storage" => sum(f["line_energy"] for f in s["faces"]),
        "modal_field_defect" => err,
        "energy_quadrature_difference" => abs(b2.energy - b.energy),
        "kinetic_growth_closure_difference" => discrepancy,
    )
end

function pair_budget(evidence, grid)
    p, m = (
        Dict(
            tag => mode_budget(joinpath(evidence, "$(grid)_$(s)_em", tag)) for
            tag in ("open", "mirror", "delayed")
        ) for s in (1, -1)
    )
    gap(tag) = p[tag]["growth"] - m[tag]["growth"]
    δrate(pop) =
        (p["delayed"]["rates"][pop] - m["delayed"]["rates"][pop]) -
        (p["mirror"]["rates"][pop] - m["mirror"]["rates"][pop])
    contributions = Dict(pop => δrate(pop) for pop in keys(p["delayed"]["rates"]))
    before, after = gap("mirror"), gap("delayed")
    frozen = before + contributions["face_flux"]
    return Dict(
        "plus" => p,
        "minus" => m,
        "plus_minus_gap_open" => gap("open"),
        "plus_minus_gap_mirror" => before,
        "plus_minus_gap_delayed" => after,
        "delay_contributions" => contributions,
        "fixed_work_gap_after" => frozen,
        "fixed_work_wrong_sign" => frozen * after < 0,
        "kinetic_delta_closure_difference" => sum(values(contributions)) - (after - before),
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: budgets.jl EVIDENCE coarse|fine or --mode MODE_DIRECTORY")
    answer = ARGS[1] == "--mode" ? mode_budget(ARGS[2]) : pair_budget(ARGS...)
    TOML.print(stdout, answer; sorted = true)
end
