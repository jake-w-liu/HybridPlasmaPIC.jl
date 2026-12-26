# Supplementary wrong-method contrasts for the measured frequencies in the
# waves log from empic_schedule_audit.jl. Read numbers only, never eval a log.
using SHA

function contrasts(path)
    lines = readlines(path)
    last(lines) == "(failed = String[],)" || error("Incomplete or failing wave run")
    # Refined nodal runs eliminate the mesh factor. k=pi/2, epsilon0=c=1,
    # electron charge, mass and number density all of unit magnitude.
    vacuum = (pi / 2)^2
    rows = Set{Tuple{Int,String,String}}()
    margin = 5e-4
    pattern =
        r"^\(owner = (\d+), plasma = :(\w+), policy = :(\w+), n = 8, count = 60, markers = 1, form = 1\.0, measured = ([\d.e+-]+),"
    println((; waves = bytes2hex(open(sha256, path)), margin))
    for line in lines
        observation = match(pattern, line)
        observation === nothing && continue
        d, plasma, policy, frequency = observation.captures
        key = (parse(Int, d), String(plasma), String(policy))
        key in rows && error("Repeated observation $key")
        push!(rows, key)
        measured = parse(Float64, frequency)
        # Pair has n_i=m_i=q_i=1. The second plasma has n_i=1/2, m_i=8, q_i=2.
        ion = plasma == "pair" ? 1.0 : 0.25
        discrepancy(chi) = abs(sqrt(vacuum + chi) - measured)
        reference = discrepancy(1 + ion)
        omitted = discrepancy(1)
        reversed = discrepancy(1 - ion)
        # Swap the two ion masses between the controls, retaining n and q.
        wrong_mass = discrepancy(1 + (plasma == "pair" ? 1 / 8 : 2.0))
        println((; key, reference, omitted, reversed, wrong_mass))
        reference <= margin || error("Physical mode differs at $key")
        min(omitted, reversed, wrong_mass) > 100margin || error("Weak contrast at $key")
    end
    expected =
        Set((d, a, b) for d = 0:3 for a in ("pair", "unequal") for b in ("dividing", "persistent"))
    rows == expected || error("Missing refined observations")
end

contrasts(only(ARGS))
