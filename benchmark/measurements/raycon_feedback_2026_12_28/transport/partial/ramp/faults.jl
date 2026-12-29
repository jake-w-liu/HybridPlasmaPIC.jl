# Physical discriminator independent of the 60.5 MHz joint-rate fit.
# Inject three wrong temporal quadratures only in private, named methods.
module PulseChallenge
using HybridPlasmaPIC, LinearAlgebra, Test
const helpers = joinpath(
    pwd(),
    "benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/common/pressure.jl",
)
include_string(@__MODULE__, first(split(read(helpers, String), "function damage(t)")), helpers)
const model = joinpath(pwd(), "src", "models", "toroidal_annulus_hybrid_pic.jl")
const marker = "function step!(st::ToroidalAnnulusHybridPIC"
const token = "midpoint = _tah_rf_midpoint_heating(st, time, h, rf_gain)"
const body = last(split(read(model, String), marker))
@assert count(token, body) == 1
function injection(name, k)
    # Physical midpoint = mean + k*(actual - mean). k=1 is production.
    altered = """
    $token
    if midpoint !== nothing
        factor=(_exact_rational(st.closure.γ)-1)*rf_gain.gain
        midpoint=map(midpoint,rf_gain.density) do value, density
            avg=factor*density
            avg+($k)*(value-avg)
        end
    end
    """
    method = "function $name(st::ToroidalAnnulusHybridPIC" * replace(body, token => altered)
    include_string(H, method, model)
end
injection("_a201_reverse!", "-1")
injection("_a201_half!", "1//2")
const c = setup(DEUTERIUM)
const temp = Float64(Q(c.base.T[1]) / ions(c).ray.temperature)
function pulse(gains, method)
    profile = (times = (0, STEP), gains = gains)
    source = electrons(c; power_envelope = profile)
    st, p = plasma(c, [beams(c, 1, 1, 1, temp)], temp; rf_heating = source)
    method(st, p, STEP)
    d = toroidal_annulus_diagnostics(st, p)
    @test iszero(d.accounting_defect)
    return vcat(only(p).v...), d.rf_heating.cumulative_work
end
@testset "Wrong temporal quadratures miss the ramp ion impulse" begin
    off, _ = pulse((0, 0), step!)
    steady, dose = pulse((1 / 2, 1 / 2), step!)
    signal = steady - off
    @test norm(signal) > 0
    for f in (step!, H._a201_old!, H._a201_reverse!, H._a201_half!)
        up, a = pulse((0, 1), f)
        down, b = pulse((1, 0), f)
        @test a == b == dose > 0
        rising = norm(up - off - 2signal / 3) / norm(signal)
        falling = norm(down - off - 4signal / 3) / norm(signal)
        println((; method = f, rising, falling, equal_work = a == b == dose))
        @test (f === step!) == (rising < 0.01)
        @test (f === step!) == (falling < 0.01)
    end
end
end
