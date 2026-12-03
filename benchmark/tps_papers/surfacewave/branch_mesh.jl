# Figure 3c: signed TM comparisons use this principal |k| mesh.
principal_tm_mesh() = (0.03, 0.045, 0.06, 0.075, 0.1, 0.12)

# Prescribed coordinates of the finite broad screen (not a root catalog).
function broad_mesh()
    return (angles = range(0, 90; length = 13), K = logrange(0.01 / 400, 3 / 400; length = 29))
end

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
