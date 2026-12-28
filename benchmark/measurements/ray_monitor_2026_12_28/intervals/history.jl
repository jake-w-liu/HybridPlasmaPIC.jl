# Compare two generations of angle handling in separate processes.
using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, Serialization, Test
const R = HybridPlasmaPIC.Raycon
function launch_table()
    base = cmod_parameters()
    args = (:cnst, :eq, :amass, :acharge, :n0, :na, :nb, :t0, :ta, :tb)
    map(
        Iterators.product((:cld2x2, :cld3x3), ((62e6, π), (63e6, -π), (80e6, 2π))),
    ) do (model, (freq, theta))
        p = RayconProblem(;
            (name => getfield(base, name) for name in args)...,
            model,
            freq,
            kphi = 0.0,
        )
        launch_ray(p; s = 0.55, theta, kr = -31.5, kz = 0.0)
    end
end

@show VERSION pathof(HybridPlasmaPIC)
@testset "Preserve the first slope-based launch under scoped replay" begin
    if ARGS[1] == "write"
        table = launch_table()
        @show table
        @test all(v -> !iszero(v[2]), table)
        serialize(ARGS[2], table)
    else
        @test ARGS[1] == "read"
        old = deserialize(ARGS[2])
        table = Base.ScopedValues.with(launch_table, R._rounded_monitor_replay => true)
        @test isequal(table, old)
        original = Base.ScopedValues.with(launch_table, R._legacy_monitor_replay => true)
        @test original != table
        current = launch_table()
        @show table original current
        for v in current
            @test iszero(v[2]) && iszero(v[4])
        end
        @test !R._rounded_monitor_replay[] && !R._legacy_monitor_replay[]
    end
end
