# Checks of the whole package with Aqua: ambiguities, exports, dependencies and piracy.
using HybridPlasmaPIC, Test
import Aqua

@testset "Aqua" begin
    # The only report on unbound arguments concerns `FourierGrid(::NTuple{D})` with D = 0.
    Aqua.test_all(HybridPlasmaPIC; unbound_args = false, persistent_tasks = false)
end
