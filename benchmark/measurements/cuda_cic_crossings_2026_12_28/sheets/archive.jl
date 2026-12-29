include("sheet.jl")
println((; VERSION, julia_threads = Threads.nthreads(), blas_threads = BLAS.get_num_threads()))
const ROOT = dirname(dirname(@__DIR__))
const CX = joinpath(ROOT, "cuda_cic_crossings_2026_12_28")
const RP = joinpath(ROOT, "cuda_cartesian_proper_2026_12_27")
const TS = joinpath(ROOT, "cuda_wave_controls_2026_12_27")
const PH = joinpath(ROOT, "cuda_paired_faces_2026_12_27")
function number(text, field)
    cap = only(match(Regex(field * " = ([^,\\)]+)"), text).captures)
    parse(Float64, cap)
end
function record(path, prefix)
    only(filter(startswith(prefix), readlines(path)))
end
function orig_class(D, T)
    path = joinpath(ROOT, "cuda_cartesian_electrostatic_2026_12_27", "cewave1.txt")
    text = record(path, "(D = $D, T = $T,")
    mesh = only(match(r", mesh = \[([^\]]+)\]", text).captures)
    x, v = map(s -> parse.(Float64, split(s)), split(mesh, ";"))
    return Tuple(zip(x, v))
end
function device(path, D, T, m, case = :classical)
    if case === :classical
        line = record(path, "(D = $D, T = $T, m = $m,")
        return (number(line, "position"), number(line, "velocity"))
    end
    parallel = case === :parallel
    text = record(
        path,
        "(R = $T, D = $D, parallel = $parallel, discrete = false, m = $m, steps = 128,",
    )
    return (number(text, "position"), number(text, "velocity"), number(text, "proper"))
end
function gate(T)
    limit = T === Float32 ? 6e-5 : 1e-9
    cic = tsc = cross = proper = 0.0
    missed_CIC = 0
    missed_TSC = Dict("641" => 0, "6" => 0)
    for D = 1:3
        original = orig_class(D, T)
        P = order.(original[1:2], original[2:3])
        predicted = map(ORIG) do m
            z = particles(D, :classical, m, :CIC)
            err(z, exact(D, :classical, m))[1:2]
        end
        P0 = order.(predicted[1:2], predicted[2:3])
        @test map(within, P) == map(within, P0)
        missed_CIC += !all(within, P)
        for (a, b) in zip(predicted, original)
            diff = maximum(abs, a .- b)
            @test diff < limit
            cic = max(cic, diff)
        end
        println((; T, D, shape = :CIC, orders = P, order_prediction = P0))
        for m in (32, 64, 128, 256)
            m == 256 && D == 3 && continue
            z = particles(D, :classical, m, :CIC)
            theory = err(z, exact(D, :classical, m))[1:2]
            for release in ("641", "6")
                deviceval = device(joinpath(CX, "cx261" * release * ".txt"), D, T, m)
                diff = maximum(abs, theory .- deviceval)
                @test diff < limit
                cross = max(cross, diff)
                @test (maximum(abs, z.x) > 4 / m) == (m >= 128)
            end
        end
        for m in ORIG
            z = particles(D, :classical, m, :TSC)
            theory = err(z, exact(D, :classical, m))[1:2]
            for release in ("641", "6")
                other = device(joinpath(TS, "device" * release * ".txt"), D, T, m)
                diff = maximum(abs, theory .- other)
                @test diff < limit
                tsc = max(tsc, diff)
            end
        end
        for case in (:parallel, :transverse)
            predicted = map(ORIG) do m
                a = particles(D, case, m, :TSC)
                ref = exact(D, case, m)
                @test maximum(err(ref, continuum(sheet(D, case, m)))) * AMP < 1e-12
                @test maximum(abs, vec(sum(a.u, dims = 2)) ./ m - stream(D, case)) < 1e-13
                err(a, ref)
            end
            pp = order.(predicted[1:2], predicted[2:3])
            for release in ("641", "6")
                path = joinpath(RP, "relx3wave" * release * ".txt")
                dev = map(m -> device(path, D, T, m, case), ORIG)
                for (a, b) in zip(dev, predicted)
                    diff = maximum(abs, a .- b)
                    @test diff < limit
                    proper = max(proper, diff)
                end
                pd = order.(dev[1:2], dev[2:3])
                for j = 1:3
                    miss(xs) = any(p -> !(1.7 < p[j] < 2.2), xs)
                    @test miss(pd) == miss(pp)
                    missed_TSC[release] += miss(pd)
                end
                release == "641" &&
                    println((; T, D, case, shape = :TSC, orders = pd, order_prediction = pp))
            end
        end
    end
    @test missed_CIC == 3
    @test all(==(7), values(missed_TSC))
    println((; T, maximum_discrepancies = (; cic, tsc, cross, proper), missed_CIC, missed_TSC))
end

# Paired anisotropic heat's negative transpose is evaluated from each
# one-sided directional product, including the full 3D magnetic norm.
function heat(D, T, m)
    b = [1, -2, 3][1:D]
    K = Matrix{Float64}(I, D, D) / 16 + 3b * b' / (16 * 14)
    h = 4 / m
    wave = cospi.(2 * (0:m-1) / m)
    p = Float64.(T.(1 .+ wave ./ 4))
    rate = zeros(m)
    energy = 0.0
    for side = 0:2^D-1, i = 1:m
        sign = [isodd(side >> (d - 1)) ? 1 : -1 for d = 1:D]
        grad = [(p[mod1(i + s, m)] - p[i]) / (s * h) for s in sign]
        flux = K * grad
        energy += dot(flux, grad) / 2^D
        for d = 1:D
            a = flux[d] / (sign[d] * h * 2^D)
            rate[mod1(i + sign[d], m)] -= a
            rate[i] += a
        end
    end
    @test abs(sum(rate)) < 1e-12
    @test abs(dot(p, rate) + energy) < 1e-12
    @test energy > 0
    k = pi / 2
    continuum = k^2 * sum(K)
    sampled = maximum(abs, rate + wave * (continuum / 4))
    symbols = Float64[]
    for side = 0:2^D-1
        z = map(1:D) do d
            sign = isodd(side >> (d - 1)) ? 1 : -1
            (cispi(2 * sign / m) - 1) / (sign * h)
        end
        push!(symbols, real(dot(z, K * z)))
    end
    ideal = abs(sum(symbols) / 2^D - continuum) / 4
    file = m == 64 ? "face3ref" : "face3phys"
    prefix = "(T = $T, D = $D, m = $m, " * (m == 64 ? "b = (1, -2, 3)," : "")
    actual = number(record(joinpath(PH, file * ".txt"), prefix), "continuum")
    @test abs(actual - sampled) < 4D * eps(T)
    return (ideal, sampled, actual)
end

@testset "Historical controls, all original misses retained" begin
    for T in (Float32, Float64)
        gate(T)
        largest = 0.0
        for D = 1:3
            a = map(m -> heat(D, T, m), OTHERS)
            p = order.(a[1:3], a[2:4])
            @test all(1.8 .< p[1] .< 2.2) == (D == 1)
            @test all(1.8 .< p[2] .< 2.2)
            largest = max(largest, maximum(x -> abs(x[2] - x[3]), a))
            println((; T, D, heat_orders_ideal_sampled_device = p))
        end
        println((; T, heat_max_delta = largest))
    end
    for D = 1:3, f in (0.0, 0.25, 0.5, 0.75, 1.0)
        rhs = sum(binomial(D, r) * f^r * (1 - f)^(D - r) for r = 0:D)
        old = sum(binomial(D, r) * f^r * (1 - f)^D for r = 0:D)
        @test rhs == 1
        @test old == (1 - f^2)^D
        f > 0 && (@test old != 1)
    end
    println((; maxrss = Sys.maxrss()))
end
