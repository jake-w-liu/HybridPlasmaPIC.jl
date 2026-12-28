# Reuse the archived launch, observations and gates without modifying
# any of the earlier measurement files.
const controls = joinpath(@__DIR__, "..", "cuda_wave_controls_2026_12_27")
const launch = joinpath(@__DIR__, "..", "cuda_polytropic_power_2026_12_27", "wave.jl")
const source = read(launch, String)
const select_power = "polytropic_power = :scaled,"
@assert count(select_power, source) == 1
Base.include_string(
    @__MODULE__,
    replace(
        source,
        select_power =>
            select_power * "particle_coordinates = T === Float32 ? :compensated : nothing,",
    ),
    launch,
)
include(joinpath(controls, "linear.jl"))
const experiment = joinpath(controls, "acoustic.jl")
const tests = read(experiment, String)
Base.include_string(@__MODULE__, tests[first(findfirst("@testset", tests)):end], experiment)
