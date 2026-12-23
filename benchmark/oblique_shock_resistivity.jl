# How the oblique shock of validation case 42 depends on the resistivity.
#
#   julia --startup-file=no --threads=1 --project=. benchmark/oblique_shock_resistivity.jl ETA
#
# Preisser et al. (2020) used a small resistivity without giving its value. Case 42 has none. This
# script repeats its first run with the resistivity ETA, in units of the inflow field over the
# charge density, and prints the speed of the front, the field behind it, the peak and the profiles.
using Printf
include(joinpath(@__DIR__, "..", "validation", "42_preisser2020_oblique_shock", "shock.jl"))

function main()
    length(ARGS) == 1 || error("Usage: oblique_shock_resistivity.jl ETA")
    resistivity = parse(Float64, only(ARGS))
    history, cost = _oblique_shock_history((; _OBLIQUE_BASE..., resistivity))
    (; speed, scatter, behind, peak, profiles) = _oblique_means(history)
    println("resistivity $resistivity ", (; speed, scatter, behind, peak, cost...))
    println("  x from front        B  protons   helium")
    for (row, x) in enumerate(_OBLIQUE_WINDOW)
        (; B, protons, helium) = profiles
        @printf("%14.1f %8.4f %8.4f %8.5f\n", x, B[row], protons[row], helium[row])
    end
    return nothing
end

main()
