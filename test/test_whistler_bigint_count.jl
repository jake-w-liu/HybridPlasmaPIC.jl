module TestWhistlerBigIntCount
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC

multiplier(method) = method === :cn ? cn_multiplier : H.euler_multiplier

@testset "Whistler exact fixed-counter admission" begin
    for count in BigInt.((0, 1, typemax(Int)))
        actual = H._whistler_fixed_count(count)
        if count > 0
            @test actual isa Int && BigInt(actual) == count
        else
            @test actual === count
        end
    end
    # Test the admission boundary without executing astronomical histories.
    for count in (BigInt(-1), BigInt(typemax(Int)) + 1)
        @test H._whistler_fixed_count(count) === count
    end
    for value in (Int8(1), UInt128(0), true)
        @test H._whistler_fixed_count(value) === value
    end
end

@testset "BigInt packet ordered histories" begin
    for method in (:cn, :euler),
        T in (Float16, Float64),
        dt in (-T(0), T(0.05), floatmax(T)),
        (n, band) in ((1, nothing), (7, 1))

        initial = run_whistler(; method, dt, n, band, nsteps = BigInt(0), seed = 9)
        expected = copy(initial.bhat)
        for steps = 0:3
            # One rounded multiplication per mode and step, in step order.
            steps > 0 && (expected .*= multiplier(method).(initial.ω, dt))
            actual = run_whistler(; method, dt, n, band, nsteps = BigInt(steps), seed = 9)
            energy = sum(abs2, expected)
            @test reinterpret(UInt64, actual.bhat) == reinterpret(UInt64, expected)
            @test reinterpret(UInt64, actual.ω) == reinterpret(UInt64, initial.ω)
            @test reinterpret(UInt64, [actual.energy0, actual.energyN, actual.energy_ratio]) ==
                  reinterpret(UInt64, [initial.energy0, energy, energy / initial.energy0])
        end
    end
end

struct ObservedStep <: Real
    calls::Vector{Float64}
end
Base.isfinite(::ObservedStep) = true
function factor(f, omega, dt)
    push!(dt.calls, omega)
    return f(omega, 0.2 + length(dt.calls) * eps(0.2))
end
H.cn_multiplier(omega::Float64, dt::ObservedStep) = factor(cn_multiplier, omega, dt)
H.euler_multiplier(omega::Float64, dt::ObservedStep) = factor(H.euler_multiplier, omega, dt)

@testset "BigInt counts preserve generic timestep evaluation" begin
    for method in (:cn, :euler)
        dt = ObservedStep(Float64[])
        initial = run_whistler(; method, dt, n = 7, nsteps = BigInt(0))
        @test isempty(dt.calls)
        expected = copy(initial.bhat)
        for _ = 1:5, m in eachindex(expected)
            expected[m] *= multiplier(method)(initial.ω[m], dt)
        end
        expected_calls = copy(dt.calls)
        empty!(dt.calls)
        actual = run_whistler(; method, dt, n = 7, nsteps = BigInt(5))
        @test dt.calls == expected_calls == repeat(initial.ω, 5)
        @test reinterpret(UInt64, actual.bhat) == reinterpret(UInt64, expected)
    end
end

packet_bytes(n, nsteps, dt, method) = @allocated run_whistler(; n, nsteps, dt, method)

# Float16 timesteps take the mixed-precision multiplier dispatch.
@testset "Bounded BigInt packet count allocation" begin
    for method in (:cn, :euler), T in (Float16, Float64), n in (8, 128), steps in (1, 100)
        count, dt = BigInt(steps), T(0.05)
        for _ = 1:2
            packet_bytes(n, count, dt, method)
            packet_bytes(n, steps, dt, method)
        end
        for sample = 1:3
            big_bytes = packet_bytes(n, count, dt, method)
            fixed_bytes = packet_bytes(n, steps, dt, method)
            difference = abs(big_bytes - fixed_bytes)
            if difference > 512
                @info "Whistler allocation sample exceeded its budget" method T n steps sample big_bytes fixed_bytes
            end
            @test difference <= 512
        end
    end
end
end
