# The four archives contain the published samples, profile vectors and
# decisions. Full simulation histories were not retained with those jobs.
using Test
include(joinpath(pwd(), "validation", "42_preisser2020_oblique_shock", "campaign.jl"))
const ARCHIVES = joinpath(@__DIR__, "..", "..", "oblique_pressure_2026_12_28")
table(name) = map(line -> split(line, '\t'), readlines(joinpath(ARCHIVES, name))[2:end])

function check_scores(tag)
    fields = table("profiles$tag.tsv")
    metrics = table("metrics$tag.tsv")
    cases =
        startswith(tag, "46") ? [("mesh", "published_mesh"), ("mesh", "base")] :
        [
            ("base", "published_base"),
            ("ten_percent", "published_ten_percent"),
            ("width", "base"),
            ("steps", "base"),
        ]
    vector(run, q) = [parse(Float64, r[4]) for r in fields if r[1] == run && r[2] == q]
    for (a, b) in cases, q in ("B", "protons", "helium")
        label = startswith(b, "published") ? b : a
        metric = "$(label)_$(q)_profile"
        old = only(filter(r -> r[1] == metric, metrics))
        e = _oblique_difference(Symbol(q), vector(a, q), vector(b, q))
        limit = _OBLIQUE_LIMITS[Symbol(q)]
        @test limit == parse(Float64, old[6])
        @test (e <= limit ? "pass" : "fail") == old[7]
        @test abs(e - parse(Float64, old[5])) < 2e-15
        println((; tag, metric, e, delta = e - parse(Float64, old[5])))
    end
end

@testset "Preserved oblique shock profile decisions" begin
    foreach(check_scores, ["42", "42_enthalpy", "46", "46_enthalpy"])
    for pct in (1, 10)
        reference = _oblique_reference(pct, only(ARGS))
        label = pct == 1 ? "published_base" : "published_ten_percent"
        expected = only(filter(r -> r[1] == "$(label)_behind", table("metrics42.tsv")))
        @test abs(reference.behind - parse(Float64, expected[3])) < 2e-15
        println((; pct, reference.behind))
    end
end
