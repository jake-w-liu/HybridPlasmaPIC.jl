using HybridPlasmaPIC, Test, LinearAlgebra, Random
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
@assert VERSION == v"1.13.5" && Threads.nthreads() == 1 && BLAS.get_num_threads() == 1
function clocks(rng, T)
    low = exponent(nextfloat(zero(T)))
    high = exponent(floatmax(T)) - 30
    for i = 1:500
        times = T[]
        sums = Q[]
        e = rand(rng, low:high)
        t = zero(T)
        total = Q(0)
        for k = 1:rand(rng, 4:12)
            delta = if k == 1
                max(ldexp(one(T) + rand(rng, T), e), nextfloat(zero(T)))
            else
                max(eps(t), ldexp(one(T) + rand(rng, T), rand(rng, e-precision(T)-8:e+8)))
            end
            new = t + delta
            @assert isfinite(new) && new > t
            total += Q(delta)
            @test H._tah_rf_elapsed_valid(total, nothing, new, k, delta)
            @test H._tah_rf_elapsed_valid(total, t, new, k, delta)
            t = new
            push!(times, t)
            push!(sums, total)
        end
        exact = [(q, q) for q in sums[1:end-1]]
        fixed = [(Q(t), Q(t)) for t in times[1:end-1]]
        @test H._tah_ion_rf_release_clock(T, exact, total, t, false)
        @test H._tah_ion_rf_release_clock(T, fixed, total, t, true)
    end
end
function sums(T)
    lo = nextfloat(zero(T))
    hi = floatmax(T)
    for n in (511, 512, 513, 8193)
        x = repeat(
            T[lo, hi, one(T), prevfloat(one(T)), floatmin(T), prevfloat(hi), nextfloat(one(T))],
            cld(n, 7),
        )[1:n]
        v = (circshift(x, 1), circshift(x, 3), -circshift(x, 2))
        sumq = H._weighted_speed_square_sum(x, v)
        flow = H._weighted_velocity_sum(x, v)
        exp_kin = sum(Q(x[i]) * sum(Q(u[i])^2 for u in v) for i in eachindex(x))
        exp_mom = map(u -> sum(Q(x[i]) * Q(u[i]) for i in eachindex(x)), v)
        @test sumq == exp_kin && flow == exp_mom
    end
end
function mapstudy(T)
    p = H.Raycon.cmod_parameters()
    u = PlasmaUnits(1e20, 1.0, p.cnst.mp, p.cnst.e, 4e-7 * pi, p.cnst.c)
    m = ToroidalAnnulusGrid((3, 5, 3); R0 = 2.0, r_inner = 0.25, r_outer = 0.5, T)
    for dep in (:midpoint, :resolved), n in (4, 16, 128, 1024)
        sigma = collect(range(0.0, 1.0, length = n + 1))
        y = zeros(4, n + 1)
        y[1, :] .= 2.25 .+ 0.25 .* sigma
        amp =
            (; sigma, y, dep = [sigma'; (sigma .^ 2)'; zeros(1, n + 1)] ./ 4, status = :end_of_span)
        data = (rays = [(; status = :end_of_span)], amplitude = [amp])
        build() = raycon_annulus_ion_heating(
            m,
            u,
            p,
            data;
            ion_species = 2,
            population = 1,
            ion_power = 1.0,
            deposition_scale = 1.0,
            deposition = dep,
        )
        out = @timed build()
        @test out.value.annulus_power == 3sum(out.value.node_power) == 1 // 4
        @test all(iszero, out.value.node_power[:, 2:end])
        @test sum(out.value.node_power[:, 1] .* (0:2)) ≈
              (1 // 12) * (2 // 3 - 1 / (6n^2) * (dep == :midpoint)) * 2 rtol = 2e-5
        println((;
            T,
            n,
            dep,
            out.time,
            out.bytes,
            retained = Base.summarysize(out.value),
            rss = Sys.maxrss(),
        ))
    end
end
@testset verbose = true "A185 numerical and resource checks" begin
    for T in (Float32, Float64)
        @testset "representable $T clocks" clocks(Xoshiro(185), T)
        @testset "signed moments $T" sums(T)
        @testset "power moments $T" mapstudy(T)
    end
end
