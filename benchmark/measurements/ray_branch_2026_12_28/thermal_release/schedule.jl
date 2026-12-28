using Test, HybridPlasmaPIC, LinearAlgebra
BLAS.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads() pathof(HybridPlasmaPIC) Sys.free_memory()
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
include(joinpath(pwd(), "test/models/support/heated_annulus.jl"))
include("setup.jl")
function scheduled(heat, env)
    envelope = H._tah_rf_envelope(env, Float64)
    return H._TAHIonRFHeating{Float64}(
        heat.geometry,
        heat.population,
        heat.ray_species,
        heat.charge,
        heat.mass,
        heat.node_power,
        heat.launch_power,
        heat.annulus_power,
        heat.outside_power,
        heat.calibration,
        envelope,
        heat.exposure_limit,
    )
end
report(run) = toroidal_annulus_diagnostics(run...).ion_rf_heating
function attempt_schedule(mode)
    h = STEP
    first_dt = mode == :constant ? prevfloat(h) : h
    heat = source()
    if mode == :ramp
        heat = scheduled(heat, (times = (0, 2h), gains = (0, 2)))
    end
    good = first_kick(heat, first_dt)
    first = report(good)
    @test first.last_work.ideal == RATE * (mode == :ramp ? Q(h) / 2 : Q(first_dt))
    step!(good..., h)
    step!(good..., h / 4)
    original = H._checkpoint_state(good...)
    altered = deepcopy(original)
    phase = altered.ion_rf_phase
    @show mode first_dt phase.opening phase.elapsed
    @show phase.opening_pending[2, 2, :] phase.pending[2, 2, :] phase.last_work.ideal
    @test iszero(phase.last_work.ideal)
    @test phase.opening_pending == phase.pending
    for grid in (phase.opening_pending, phase.pending)
        grid[2, 2, 1] = grid[2, 2, 2] = (grid[2, 2, 1] + grid[2, 2, 2]) / 2
    end
    release = LIMIT - phase.opening_pending[2, 2, 2] / RATE
    @show release phase.opening_pending[2, 2, :]
    if mode == :ramp
        @test release == Q(h) / 4
        @test 2 * release / Q(h) == 1 // 2
        println("Required first clock = h / sqrt(2), irrational")
    else
        required = phase.elapsed - Q(h) / 4 - release
        @test Q(Float64(release)) == release
        @test Q(Float64(required)) != required
        println("Required second step ", required, " cannot be Float64")
    end
    @test sum(phase.opening_pending) == sum(original.ion_rf_phase.opening_pending)
    @test sum(phase.pending) == sum(original.ion_rf_phase.pending)
    replay = first_kick(heat, first_dt)
    H._restore_checkpoint_state!(replay..., original)
    @test H._checkpoint_state(replay...).ion_rf_phase.pending == original.ion_rf_phase.pending
    accepted = true
    try
        H._restore_checkpoint_state!(replay..., altered)
    catch err
        err isa ArgumentError || rethrow()
        println("Refused: ", err)
        accepted = false
    end
    @show accepted
    step!(good..., h)
    step!(replay..., h)
    @show report(good).last_work.ideal report(replay).last_work.ideal maximum(
        abs,
        good[2][3].v[3] - replay[2][3].v[3],
    )
    @test report(good).last_work.ideal == RATE * LIMIT
    if !accepted
        @test report(good).last_work.ideal == report(replay).last_work.ideal
        @test good[2][3].v == replay[2][3].v
    end
    return accepted
end
@testset "Original schedule admittance" begin
    for mode in (:ramp, :constant)
        @test attempt_schedule(mode) == ("original" in ARGS)
        flush(stdout)
    end
end
@show Sys.maxrss() Sys.free_memory()
