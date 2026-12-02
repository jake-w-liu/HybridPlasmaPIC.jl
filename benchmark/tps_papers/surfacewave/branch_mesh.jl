# Prescribed independent K coordinates from the SVC refined-branch specification;
# a solved marginal/peak is never substituted for a grid coordinate.
function branch_mesh(angle)
    upper = (
        angle == 60 ? 0.0014 :
        angle == 75 ? 0.0026 : angle == 90 ? 0.0035 : error("unknown displayed branch: $angle")
    )
    return vcat(
        collect(logrange(2.5e-6, 2.5e-5; length = 25)),
        collect(range(2.5e-5, upper; length = 161))[2:end],
    )
end
