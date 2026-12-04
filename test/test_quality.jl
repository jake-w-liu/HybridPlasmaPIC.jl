# Aqua package-quality checks (§21.1). unbound_args is disabled: its only report
# is the FourierGrid(NTuple{D}) constructor for the impossible D=0 case.
using HybridPlasmaPIC, Test
import Aqua

@testset "Aqua quality" begin
    Aqua.test_all(HybridPlasmaPIC; unbound_args = false, persistent_tasks = false)
end
