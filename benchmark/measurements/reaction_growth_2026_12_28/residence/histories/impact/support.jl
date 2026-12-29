using HybridPlasmaPIC, Random, Serialization, Test

include(joinpath(pwd(), "test", "integrators", "support", "ionizing.jl"))
function fixture(T, impact, law)
    g = FourierGrid((4,), (one(T),))
    recoil = impact ? (; neutral_mass = 5, electron_fraction = 0.4) : nothing
    started(
        g,
        together(g, [(0.25,)]);
        neutral_inventory = 1,
        cross_section = law,
        E_iz = 1 // 8,
        impact_recoil = recoil,
    )
end
for T in (Float32, Float64), impact in (true, false)
    valid = table((0, 0.25, 1), (2^20, 2^20, 2^20), :zero)
    s = fixture(T, impact, valid)
    step!(s..., T(1 / 16))
    step!(s..., T(1 / 16))
    saved = H._checkpoint_state(s...)
    @assert saved.total.events == 1 && iszero(saved.last.events)
    for (kind, damaged) in (
        (:global, table((0, 1 // 8, 1), (2^20, 0, 0), :hold)),
        (:local, table((0, 0.25, 1), (2^20, 0, 0), :zero)),
    )
        dest = fixture(T, impact, damaged)
        d = merge(saved, (; cross_section = H._checkpoint_state(dest...).cross_section))
        mktempdir() do dir
            raw = joinpath(dir, "receipt")
            serialize(raw, d)
            try
                load_checkpoint!(dest..., raw)
                @test ORIGINAL
                println((; T, impact, kind, status = :accepted))
            catch err
                err isa ArgumentError || rethrow()
                @test !ORIGINAL
                println((; T, impact, kind, status = :refused, err.msg))
            end
        end
    end
end
