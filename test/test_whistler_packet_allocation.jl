module TestWhistlerPacketAllocation
using HybridPlasmaPIC, Test
include("whistler_allocation_record.jl")
const H = HybridPlasmaPIC

bits(x::Float64) = reinterpret(UInt64, x)
bits(x::ComplexF64) = (bits(real(x)), bits(imag(x)))
function same_packet(actual, initial, evolved)
    energy = sum(abs2, evolved)
    @test bits(actual.energy0) == bits(initial.energy0)
    @test bits(actual.energyN) == bits(energy)
    @test bits(actual.energy_ratio) == bits(energy / initial.energy0)
    @test bits.(actual.bhat) == bits.(evolved)
    @test bits.(actual.ω) == bits.(initial.ω)
end
multiplier(method) = method === :cn ? cn_multiplier : H.euler_multiplier

# Recompute in the original step-major order: one rounded multiplication per
# mode and step. Powers of a factor or deferred stores do not preserve it.
function check_history(; steps = 3, method = :cn, dt = 0.05, kwargs...)
    initial = run_whistler(; method, dt, nsteps = 0, kwargs...)
    evolved = copy(initial.bhat)
    for step = 0:steps
        step > 0 && (evolved .*= multiplier(method).(initial.ω, dt))
        same_packet(run_whistler(; method, dt, nsteps = step, kwargs...), initial, evolved)
    end
end

@testset "Whistler packet ordered histories" begin
    for method in (:cn, :euler),
        T in (Float16, Float64),
        dt in (-T(0), nextfloat(T(0)), T(0.05), floatmax(T)),
        (n, band) in ((4, nothing), (7, 1))

        check_history(; method, dt, n, band, seed = 4)
    end
    # Exceptional and zero frequencies with a stiff timestep.
    cases = (
        (floatmin(Float64), 1.0, sqrt(floatmin(Float64))),
        (0.0, 1.0, floatmin(Float64)),
        (big(1) // big(3), big(7) // big(11), Float64(2π)),
    )
    for (B0, n0, L) in cases, method in (:cn, :euler), sign in (-1, 1)
        check_history(; n = 4, method, B0 = sign * B0, n0, L, dt = floatmax(Float64))
    end
    for I in (UInt8, BigInt), step in (0, 5)
        @test isequal(
            run_whistler(; n = I(7), nsteps = I(step), band = I(1)),
            run_whistler(; n = 7, nsteps = step, band = 1),
        )
    end
    for count in (false, true)
        @test isequal(
            run_whistler(; n = 4, nsteps = count),
            run_whistler(; n = 4, nsteps = Int(count)),
        )
    end
end

struct ObservedStep <: Real
    value::Float64
    calls::Vector{Float64}
end
Base.isfinite(dt::ObservedStep) = isfinite(dt.value)
function observed_factor(f, omega, dt)
    push!(dt.calls, omega)
    return f(omega, dt.value + length(dt.calls) * eps(dt.value))
end
H.cn_multiplier(omega::Float64, dt::ObservedStep) = observed_factor(cn_multiplier, omega, dt)
H.euler_multiplier(omega::Float64, dt::ObservedStep) =
    observed_factor(H.euler_multiplier, omega, dt)

@testset "Generic timestep evaluation and settings compatibility" begin
    for method in (:cn, :euler)
        for dt in (1 // 3, big(1), π)
            check_history(; method, dt, n = 4)
        end
        # One non-default BigFloat setting; cn_multiplier under every mode is
        # covered by linear_cn_bigfloat_fixture.jl.
        dt = BigFloat(1 // 3; precision = 113)
        stored = (precision(dt), Base.decompose(dt))
        setprecision(BigFloat, 24) do
            setrounding(BigFloat, RoundDown) do
                check_history(; method, dt, n = 4)
                @test precision(BigFloat) == 24 && rounding(BigFloat) === RoundDown
                @test (precision(dt), Base.decompose(dt)) == stored
            end
        end
        dt = ObservedStep(0.2, Float64[])
        initial = run_whistler(; method, dt, n = 4, nsteps = 0)
        @test isempty(dt.calls)
        expected = copy(initial.bhat)
        for _ = 1:3, m in eachindex(expected)
            expected[m] *= multiplier(method)(initial.ω[m], dt)
        end
        calls = copy(dt.calls)
        empty!(dt.calls)
        actual = run_whistler(; method, dt, n = 4, nsteps = 3)
        @test dt.calls == calls == repeat(initial.ω, 3)
        same_packet(actual, initial, expected)
    end
    # Frequency range is checked before the method, and the method without steps.
    for method in (:cn, :invalid)
        @test_throws ArgumentError run_whistler(;
            method,
            nsteps = 0,
            n = 4,
            B0 = floatmax(Float64),
            L = floatmin(Float64),
        )
    end
    @test_throws ArgumentError run_whistler(; method = :invalid, nsteps = 0)
end

packet_record(nsteps, dt, B0, n0, L) =
    allocation_record(() -> run_whistler(; n = 4, nsteps, dt, B0, n0, L))

@testset "Hardware packet allocation is independent of step count" begin
    for (B0, n0, L, dt) in (
        (1.0, 1.0, Float64(2π), 1e-6),
        (floatmin(Float64), 1.0, sqrt(floatmin(Float64)), floatmax(Float64)),
        (big(1) // big(3), big(7) // big(11), Float64(2π), floatmax(Float64)),
    )
        short = packet_record(1, dt, B0, n0, L)
        @test !isempty(short.records)
        @test short == packet_record(100, dt, B0, n0, L)
    end
end

@testset "Allocation oracle detects a growing step history" begin
    # Inject the generic timestep that appends one frequency per step and mode.
    # Give each call a fresh history, including the warmup and the count sample.
    traced(steps) = allocation_record(
        () -> run_whistler(; n = 8, nsteps = steps, dt = ObservedStep(1e-6, Float64[])),
    )
    requested(r) = sum(size * count for ((_, size), count) in r.records)
    short, long = traced(1), traced(100)
    @test long.count > short.count
    @test requested(long) - requested(short) > 4096
end

packet_bytes(n, nsteps) = @allocated run_whistler(; n, nsteps, dt = 1e-6, L = Float64(2π))

# Positive BigInt counts are bounded against fixed counts per mode count in
# test_whistler_bigint_count.jl. A zero BigInt count keeps the generic loop.
@testset "Zero BigInt step count cost is independent of mode count" begin
    extras = Int[]
    for n in (8, 128)
        for _ = 1:2
            packet_bytes(n, BigInt(0))
            packet_bytes(n, 0)
        end
        push!(extras, packet_bytes(n, BigInt(0)) - packet_bytes(n, 0))
    end
    # A per-mode BigInt iteration cost would differ by megabytes.
    @test abs(extras[1] - extras[2]) <= 4096
end
end
