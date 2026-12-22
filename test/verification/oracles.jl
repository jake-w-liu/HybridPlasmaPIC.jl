# Comparison of measured numbers with a reference and the published shock data.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

@testset "Every number of the reference must be measured and close enough" begin
    compare(measured; options...) =
        compare_to_reference(measured, (; a = 2.0, b = -4, zero = 0); options...)
    result = compare((; a = 2.5, b = -4, zero = 0.5, other = 7); rtol = 0.2, atol = 0.25)
    # The allowed errors are 0.65, 1.05 and 0.25.
    @test !result.pass
    @test result.maxrelerr == 2
    details = [(:a, 2.5, 2, 0.25, true), (:b, -4, -4, 0, true), (:zero, 0.5, 0, 2, false)]
    @test result.details == details
    @test compare((; a = 2.5, b = -4, zero = 0.25); rtol = 0.2, atol = 0.25).pass
    @test compare((; a = 2.5, b = -4, zero = 0.5)).maxrelerr == 0.5
    lost = compare((; a = 2, b = -4))
    @test (lost.pass, lost.maxrelerr) == (false, Inf)
    @test isequal(lost.details[3], (:zero, NaN, 0.0, Inf, false))
    exact = (; a = 2, b = -4, zero = 0)
    check_inputs(
        "rtol must be finite and non-negative" => () -> compare(exact; rtol = -1),
        "atol must be finite and non-negative" => () -> compare(exact; atol = Inf),
        "measured field a must be finite" => () -> compare((; exact..., a = NaN)),
        "reference field a must be finite" => () -> compare_to_reference(exact, (; a = Inf)),
    )
end

# The numbers were read from the file on Zenodo that has this checksum.
@testset "The published shock data are those of the file" begin
    @test published_hybrid_reference_ids() == (:preisser2020_65deg_Bavg_y,)
    source = published_hybrid_reference_metadata()
    @test source.doi == "10.5281/zenodo.3697360"
    @test source.file_checksum == "md5:2ea4f239d7221cd52607705f383161a1"
    for (alpha_fraction, minimum, maximum, mean) in (
        (0.01, 0.9968850596311658, 3.698209909020219, 1.924506582194626),
        (0.05, 0.997214995499391, 3.500705042674052, 1.9245920883357377),
        (0.10, 0.9969985157435545, 3.5037309774874927, 1.9378039653740708),
    )
        data = published_hybrid_reference(; alpha_fraction)
        @test (data.Bavg_y_min, data.Bavg_y_max, data.Bavg_y_mean) == (minimum, maximum, mean)
        @test (data.thetaBn_deg, data.alpha_fraction, data.nsamples) == (65, alpha_fraction, 1000)
        changed = (; data..., Bavg_y_mean = 1.01 * mean)
        compare(x; rtol) = compare_to_published_hybrid_reference(x; alpha_fraction, rtol)
        @test compare(data; rtol = 0).pass
        @test compare(changed; rtol = 0.02).pass
        @test !compare(changed; rtol = 0.005).pass
        @test compare(data; rtol = 0).metadata === source
    end
    check_inputs(
        "unknown published hybrid reference x" => () -> published_hybrid_reference_metadata(:x),
        "unknown published hybrid reference x" => () -> published_hybrid_reference(; id = :x),
        "unsupported alpha_fraction" => () -> published_hybrid_reference(; alpha_fraction = 0.02),
        "must be finite" => () -> published_hybrid_reference(; alpha_fraction = NaN),
    )
end
