using HybridPlasmaPIC, Test, Statistics
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("physical NVIDIA device required")
CUDA.allowscalar(false)
include(joinpath(pwd(), "benchmark/support/cuda_calls.jl"))

# An independent integer implementation of Philox4x32-10. A neutral
# ordinal is the first half of the counter.
const RADIX = UInt64(1) << 32
const CAP = 16384
const SEEDS = 645:652
const LEVELS = (4, 8, 16, 32)
function block(seed, slot, channel, domain)
    a, b, c, d = UInt64.((slot, 0, channel, domain))
    k1, k0 = divrem(UInt64(seed), RADIX)
    for _ = 1:10
        p, x = divrem(0xd2511f53 * a, RADIX)
        q, y = divrem(0xcd9e8d57 * c, RADIX)
        a, b, c, d = xor(q, b, k0), y, xor(p, d, k1), x
        k0 = mod(k0 + 0x9e3779b9, RADIX)
        k1 = mod(k1 + 0xbb67ae85, RADIX)
    end
    return a, b
end
function elapsed(seed, slot)
    h, l = block(seed, slot, 0, 0x50484f54)
    return -log((Float64((h * RADIX + l) ÷ 4096) + 0.5) * 0x1p-52) / 2
end
function position(seed, slot, axis, L::T) where {T}
    h, l = block(seed, slot, axis, 0x50414952)
    y = T(Float64((h * RADIX + l) ÷ 2048) * 0x1p-53 * Float64(L))
    return y == L ? zero(T) : y
end
function direction(seed, slot)
    for i = 0:100
        a, b = block(seed, slot, i, 0x5245434f)
        r = Int(a % 4)
        r == 3 || return 1 + r, isodd(b) ? -1 : 1
    end
    error("direction draws exhausted")
end

function make(n::NTuple{D}, T, seed, steps, energy) where {D}
    ps = [device(ParticleSet{D,T}(0; q = T(2i - 3) / 8, m = T(2i - 1))) for i = 1:2]
    photoionization = (;
        seed,
        capacity = CAP,
        hazard = 2,
        weight = 1 / CAP,
        photon_energy = energy,
        binding_energy = 1,
    )
    return init!(
        cuda_electrostatic_stepper(
            n,
            map(T, n),
            ps;
            dt = 0.5 / steps,
            photoionization,
            shape = CIC(),
        ),
    )
end

function clock(st, seed, steps, order, t)
    delays = Float64[]
    cursor = 0
    dt = 0.5 / steps
    for k = 1:steps
        step!(st)
        issued = st.pair_supply
        upto = searchsortedlast(t, k * dt)
        @test (issued.born, issued.last_born) == (upto, upto - cursor)
        append!(delays, k * dt .- view(t, cursor+1:upto))
        cursor = upto
    end
    s = cuda_electrostatic_host_snapshot(st)
    @test all(iszero, s.fields.rho)
    @test all(a -> all(iszero, a), s.fields.E)
    @test all(ps -> all(v -> all(iszero, v), ps.v), s.species)
    @test last.(s.photo_source.lifetimes) == order
    a, b = s.species
    @test a.x == b.x
    @test all(i -> (a.id[i], b.id[i]) == (2order[i] - 1, 2order[i]), eachindex(a.id))
    for d in eachindex(a.x)
        L = s.configuration.L[d]
        @test all(i -> a.x[d][i] == position(seed, order[i], d, L), eachindex(a.id))
    end
    @test all(x -> 0 <= x < dt, delays)
    return mean(delays), a.x
end

function recoil(st, seed, order)
    step!(st)
    s = cuda_electrostatic_host_snapshot(st)
    a, b = s.species
    @test a.x == b.x
    @test all(iszero, s.fields.rho)
    report = cuda_electrostatic_host_diagnostics(st)
    t = report.photoionization.total_transfer
    @test t.photon_energy_absorbed == t.binding_energy + t.kinetic_energy + t.recoil_energy_rounding
    @test t.kinetic_energy == report.kinetic_energy
    @test t.recoil_energy_rounding >= 0
    T = typeof(st.dt)
    @test t.recoil_energy_rounding <= 4eps(T) * t.kinetic_energy
    bins = zeros(Int, 6)
    momentum = sqrt(big(3) / 8)
    speeds = map(m -> momentum / m, (1, 3))
    for (v, u) in zip(s.configuration.photoionization.speeds, speeds)
        @test v <= u && u - v <= 2eps(T(v))
    end
    @test all(eachindex(a.id)) do j
        axis, sign = direction(seed, order[j])
        bins[2axis-Int(sign > 0)] += 1
        all(1:3) do d
            d == axis ?
            (sign * a.v[d][j], -sign * b.v[d][j]) == s.configuration.photoionization.speeds :
            iszero(a.v[d][j]) && iszero(b.v[d][j])
        end
    end
    return bins
end

function exponent(x, y)
    a = log.(collect(x))
    c = a .- mean(a)
    return -sum(c .* log.(y)) / sum(abs2, c)
end

function study(n, T)
    delay = zeros(length(LEVELS), length(SEEDS))
    bins = zeros(Int, 6)
    axis = zeros(length(n))
    selected = Bool[]
    for (i, seed) in enumerate(SEEDS)
        samples = [elapsed(seed, p) for p = 1:CAP]
        order = sortperm(samples)
        t = samples[order]
        append!(selected, samples .<= 0.5)
        for (j, K) in enumerate(LEVELS)
            st = make(n, T, seed, K, 1)
            delay[j, i], x = clock(st, seed, K, order, t)
            if j == 1
                for d in eachindex(x)
                    axis[d] += sum(Float64, x[d]) / n[d]
                end
            end
        end
        bins .+= recoil(make(n, T, seed, 1, 1.25), seed, order)
        println((; n, T, seed, delay = delay[:, i], bins = copy(bins)))
        GC.gc(false)
        flush(stdout)
    end
    p = 1 - exp(-1.0)
    N = length(selected)
    count_z = (count(selected) - N * p) / sqrt(N * p * (1 - p))
    @test abs(count_z) < 5
    @test sum(bins) == count(selected)
    zdir = (bins .- sum(bins) / 6) ./ sqrt(sum(bins) * 5 / 36)
    zpos = (axis .- sum(bins) / 2) ./ sqrt(sum(bins) / 12)
    @test maximum(abs, zdir) < 5
    @test maximum(abs, zpos) < 5
    widths = (64, 256, 1024)
    rms = map(widths) do width
        rates = vec(mean(reshape(selected, width, :); dims = 1))
        value = sqrt(mean(abs2, rates .- p))
        @test 0.8 <= value / sqrt(p * (1 - p) / width) <= 1.2
        value
    end
    means = vec(mean(delay; dims = 2))
    time_order = exponent(LEVELS, means)
    sampling = exponent(widths, collect(rms))
    println((; n, T, N, count_z, zdir, zpos, means, time_order, rms, sampling, peak = Sys.maxrss()))
    @test 0.9 <= time_order <= 1.1
    @test 0.4 <= sampling <= 0.6
end

println((;
    VERSION,
    cuda = pkgversion(CUDA),
    gpu = CUDA.name(CUDA.device()),
    threads = Threads.nthreads(),
))
@testset "Photoionization hazard and six-axis recoil" begin
    study((16, 8), Float32)
    study((16, 8, 4), Float64)
end
