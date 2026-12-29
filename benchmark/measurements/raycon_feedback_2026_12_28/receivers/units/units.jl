module UnitsProbe
using HybridPlasmaPIC, Serialization, Test
@assert startswith(pathof(HybridPlasmaPIC), pwd())
@show VERSION pathof(HybridPlasmaPIC)
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
text = read("test/raycon/annulus_feedback.jl", String)
for regex in (
    r"(?s)function setup\(.*?(?=@testset)",
    r"(?s)function plasma\(.*?(?=@testset)",
    r"(?s)const WALLS = .*?(?=@testset)",
)
    include_string(@__MODULE__, match(regex, text).match)
end
function probe(scale)
    base = setup(DEUTERIUM)
    case = (; base..., launch = (; base.launch..., s = 0.62, sigma_span = 1e-5))
    sample = (; SURFACE..., blend_span = (0.1, 0.50))
    u = base.units
    units = PlasmaUnits(u.n0, scale * u.B0, u.mi, u.e, u.mu0, u.c)
    electron = electrons((; case..., units); feedback = sample)
    ion = ions(case; feedback = sample)
    @assert electron.projection == ion.projection
    pe = Float64(Q(case.base.T[1]) / ion.ray.temperature)
    p = beams(case, 1, 1, 1, pe)
    run = plasma(case, [p], pe; rf_heating = electron, ion_rf_heating = ion, WALLS...)
    step!(run..., STEP)
    saved = H._checkpoint_state(run...)
    d, t = only(saved.rf_feedback.samples)
    number, _, pressure = only(saved.ion_rf_phase.moments)
    tion = Float64(pressure / number * ion.ray.temperature)
    println(
        "shared opening B ratio=",
        scale,
        " electron launch inferred ",
        t,
        " keV ion launch inferred ",
        tion,
        " keV ratio=",
        t / tion,
    )
    println("normalized control charge: ", Float64(number), " electron normalized ", d / u.n0)
    mktempdir() do dir
        path = joinpath(dir, "raw")
        save_checkpoint(path, run...)
        load_checkpoint!(run..., path)
        @test isapprox(t / tion, scale^2; rtol = 64eps())
        nothing
    end
end
@testset "Temperature of the same opening" begin
    @test isnothing(probe(1.0))
    if only(ARGS) == "before"
        @test isnothing(probe(2.0))
    else
        @test_throws "require common reference units" probe(2.0)
    end
end
end
