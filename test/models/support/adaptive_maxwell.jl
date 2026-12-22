# Currents and media for the tests of the adaptive Maxwell models.
include("../../support/adaptive_maxwell.jl")
include("saved_states.jl")

diagnose = adaptive_maxwell_diagnostics
largest(values) = Float64(maximum(abs, values; init = 0))

# A particle enters the refined cell and stays in it.
const CHARGE = 1 // 2
const PLACES = ((3 / 4, 3 / 4, 1), (5 / 4, 7 / 8, 5 / 4), (3 / 2, 5 / 8, 11 / 8))
function currents_on(mesh)
    coupling = AdaptiveYeeCoupling(mesh)
    ways = [AdaptiveYeeTrajectory(Float64.(PLACES[i]), Float64.(PLACES[i+1]), CHARGE) for i = 1:2]
    return [adaptive_yee_deposit_current(coupling, [way]) for way in ways]
end

# Restarts use a periodic mesh of eight cells, or of fifteen if the first one is divided. Two
# opposite charges move in it.
const APART = ((1 / 4, 3 / 8, 1 / 8), (5 / 4, 2, 3 / 4))
function current_on_small(mesh)
    ways = map((1, -1), APART) do sign, x
        AdaptiveYeeTrajectory(Float64.(x), Float64.(x .+ (1 / 4, 3 / 4, 1 / 8)), sign * CHARGE)
    end
    return adaptive_yee_deposit_current(AdaptiveYeeCoupling(mesh), collect(ways))
end

# Each cell of the coarse box has its own medium, which all of its parts share.
function layered(mesh)
    cell(a) = cld.(a[2], 2^a[1])
    profile(k, n) = [1 + mod(sum(cell(a) .* (1, 2, k)), n) for a in mesh.addresses]
    permittivity, permeability = profile(3, 3), profile(5, 2)
    return (; permittivity, permeability, conductivity = profile(7, 5))
end

gauss_holds(r) = largest(r.electric_gauss_defect) < 1e-13
