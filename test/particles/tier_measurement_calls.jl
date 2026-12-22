# The same numbers when the operations on enclosed double-double numbers are not inlined.
import HybridPlasmaPIC
let path = joinpath(pkgdir(HybridPlasmaPIC), "src", "particles", "relativistic_priming_dd.jl")
    pattern = r"@inline function (_rel_prime_ball_(?:add|mul|div|sqrt)\()"
    text = replace(read(path, String), pattern => s"@noinline function \1")
    println("[compile] changed functions: ", count("@noinline function _rel_prime_ball", text))
    include_string(HybridPlasmaPIC, text)
end
include("tier_measurement.jl")
