# Validate what will actually be counted (also used for frozen uniform inputs and
# new triadic measurements). A finite phase alone cannot represent a singular
# determinant or certify the matrix/action and parity checks.
function census_measurement(row)
    models = ("em", "es", "mirror", "delayed")
    sectors = ("boundary", "-1", "1")
    finite_real(x) = x isa Real && !(x isa Bool) && isfinite(x)
    Set(keys(row)) == Set(models) || error("incomplete native determinant models")
    for m in models
        Set(keys(row[m])) == Set(sectors) || error("incomplete native determinant sectors")
        for s in sectors
            v = row[m][s]
            fields =
                s == "boundary" ? ("phase", "logabs") :
                ("phase", "logabs", "action_error", "parity_leak")
            Set(keys(v)) == Set(fields) &&
                all(k -> finite_real(v[k]), fields) &&
                abs(v["phase"]) <= π + 2e-15 || error("invalid native determinant $m:$s")
            if s != "boundary"
                0 <= v["action_error"] < 1e-9 && 0 <= v["parity_leak"] < 1e-9 ||
                    error("failed native action/parity audit $m:$s")
            end
            if m in ("mirror", "delayed")
                isfinite(v["logabs"] - row["em"][s]["logabs"]) || error("nonfinite log ratio")
            end
        end
    end
    return row
end

# The original uniform producer gates the absolute determinants. Its separate
# full verifier (and optional extension) additionally tests the controlled ratios.
function census_level(rows, level, previous)
    integers = Dict{String,Int}()
    step = 0.0
    for label in ("em", "es", "mirror", "delayed"), sec in ("boundary", "-1", "1")
        sig = [cis(v[label][sec]["phase"]) for v in rows]
        arc = angle.(circshift(sig, -1) .* conj.(sig))
        turns = sum(arc) / (2π)
        abs(turns - round(turns)) < 1e-9 || error("noninteger determinant winding")
        integers[label*":"*sec] = round(Int, turns)
        step = max(step, maximum(abs, arc))
    end
    pass =
        level >= 2 &&
        integers == previous &&
        all(>=(0), values(integers)) &&
        step < π / 3 &&
        all(integers[k*":boundary"] == 0 for k in ("em", "es", "mirror", "delayed"))
    return Dict(
        "integers" => integers,
        "complete" => pass,
        "samples" => length(rows),
        "maximum_phase_increment" => step,
    )
end

function check_census_level(d, expected, file)
    peak = d["maximum_phase_increment"]
    keys(d) == keys(expected) &&
        d["samples"] === expected["samples"] &&
        d["complete"] === expected["complete"] &&
        keys(d["integers"]) == keys(expected["integers"]) &&
        all(k -> d["integers"][k] === expected["integers"][k], keys(d["integers"])) &&
        peak isa Real &&
        !(peak isa Bool) &&
        abs(peak - expected["maximum_phase_increment"]) < 2e-12 ||
        error("uniform receipt disagrees with measured mesh: $file")
end
