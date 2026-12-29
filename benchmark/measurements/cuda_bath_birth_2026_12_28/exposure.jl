include("source.jl")
# Use the independent host generator and exact transfer from the
# endpoint-order study. No solver random or bath routines are called.
function key(seed, family, epoch)
    function mix(x)
        x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
        x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb
        x ⊻ (x >> 31)
    end
    k = mix(UInt64(seed) ⊻ 0x4850494350484c31)
    for y in (family, UInt64(epoch))
        k = mix((k + 0x9e3779b97f4a7c15) ⊻ y)
    end
    return k
end
function philox(k, block, channel, cell, step)
    a, b, c, d = UInt64.((block, channel, cell, step))
    lo = UInt64(0xffffffff)
    x, y = k & lo, k >> 32
    for j = 1:10
        left = 0xd2511f53 * a
        right = 0xcd9e8d57 * c
        a, b, c, d = (right >> 32) ⊻ b ⊻ x, right & lo, (left >> 32) ⊻ d ⊻ y, left & lo
        x, y = (x + 0x9e3779b9) & lo, (y + 0xbb67ae85) & lo
    end
    return (a << 32) | b, (c << 32) | d
end
function normal(k, s, p, step, d)
    z, w = philox(k, d - 1, (s << 16) + s, p, step)
    u = Float64(z >> 11) * 2.0^-53
    u > 0 || error("need exceptional zero-uniform cases")
    v = Float64(w >> 11) * 2.0^-53
    sqrt(-2log(u)) * cospi(2v)
end
function pu_oracle(v, nu, h, temp, m, normal)
    coefficient = exp(-Float64(nu) * h)
    scale = sqrt(-expm1(-2Float64(nu) * h)) * sqrt(Float64(temp) / m)
    return coefficient * Float64(v) + scale * normal
end
function exact_delta(pops, v, w)
    Q = Rational{BigInt}
    r = zeros(Q, 4)
    for i in eachindex(pops)
        ps = pops[i]
        for d = 1:3, p in eachindex(ps.weight)
            mw = Q(ps.m) * Q(ps.weight[p])
            a = Q(v[i][d][p])
            b = Q(w[i][d][p])
            r[d+1] += mw * (b - a)
            r[1] += mw * (b^2 - a^2) / 2
        end
    end
    return Tuple(r)
end

function exposed(n, T, kind; order = :bath_then_birth)
    st = make(n, T, kind; rate = 56, cap = 41, order)
    first_draw = missed = false
    s = snapshot(st)
    noise = key(WARM.seed, 0x4355444145534f55, 0)
    peak = ledger = 0.0
    total = visits = born = 0
    for j = 1:9
        last = s
        pop = length(last.species[1].id)
        s = snapshot(step!(st))
        b = s.bath_source
        @test b.previous_work === last.bath_source.total_work
        @test b.previous_momentum === last.bath_source.total_momentum
        phase = kind === :pairs ? s.pair_source : s.photo_source.phase
        @test phase.born - phase.last_born == pop
        born = phase.born
        for i = 1:2
            ps = s.species[i]
            for d = 1:3
                old = s.bath_opening[i][d]
                v = ps.v[d]
                if order === :bath_then_birth
                    @test isequal(v[pop+1:end], old[pop+1:end])
                elseif born > pop
                    @test v[pop+1:end] != old[pop+1:end]
                end
                eligible = order === :birth_then_bath ? born : pop
                for p = 1:eligible
                    z = normal(noise, i, p, j, d)
                    expected = T(
                        pu_oracle(
                            old[p],
                            WARM.frequency[i],
                            DT,
                            WARM.temperature,
                            Float64(ps.m),
                            z,
                        ),
                    )
                    peak = max(peak, abs(Float64(v[p]) - Float64(expected)))
                    @test isapprox(v[p], expected; atol = 32eps(T), rtol = 32eps(T))
                    if p > pop
                        first_draw |= abs(v[p] - old[p]) > 1e-3
                        wrong = normal(noise, i, p, j + 1, d)
                        missed |=
                            abs(
                                expected - pu_oracle(
                                    old[p],
                                    WARM.frequency[i],
                                    DT,
                                    WARM.temperature,
                                    Float64(ps.m),
                                    wrong,
                                ),
                            ) > 1e-3
                    end
                    visits += 1
                end
            end
        end
        delta = exact_delta(s.species, s.bath_opening, map(x -> x.v, s.species))
        ledger = max(ledger, maximum(abs, Float64.(delta) .- (b.last_work, b.last_momentum...)))
        @test ledger <= 512eps(Float64)
        total += phase.last_born
        @test total == born
    end
    @test visits > 0 && born >= 32
    if order === :birth_then_bath
        @test first_draw && missed
    end
    println((; n, T, kind, visits, born, peak, ledger))
    flush(stdout)
end

# With identical birth and damping velocities the signed source stays
# pointwise neutral. Each cohort has its own elapsed exposure.
function cooling(n, T; order = :bath_then_birth)
    st = make(n, T, :pairs; bath = COLD, rate = 40, cap = 37, order)
    v0 = BigFloat.(DRIFT)
    peak = kinetic = work = 0.0
    for j = 1:16
        s = snapshot(step!(st))
        r = cuda_electrostatic_host_diagnostics(st)
        expected = zero(BigFloat)
        @test s.pair_source.born == min(5j, 37)
        @test all(iszero, s.fields.rho)
        @test all(a -> all(iszero, a), s.fields.E)
        @test isequal(s.species[1].x, s.species[2].x)
        @test isequal(s.species[1].v, s.species[2].v)
        for p = 1:s.pair_source.born
            age = (j - cld(p, 5) + Int(order === :birth_then_bath)) * BigFloat(DT)
            v = v0 .* exp(-2age)
            expected += 3sum(abs2, v) / 512
            for d = 1:3
                peak = max(peak, Float64(abs(s.species[1].v[d][p] - v[d])))
            end
        end
        kinetic = max(kinetic, Float64(abs(expected - r.kinetic_energy)))
        work = max(
            work,
            abs(
                Float64(r.kinetic_energy - r.pair_source.total_transfer.kinetic_energy) -
                r.bath_source.total_work,
            ),
        )
        @test peak <= 8eps(T)
        @test kinetic <= 8eps(T)
        @test work <= 32eps(Float64)
        if j == 1 && order === :birth_then_bath
            @test r.bath_source.last_work < -1e-4
            @test abs(Float64(r.kinetic_energy - r.pair_source.total_transfer.kinetic_energy)) >
                  1e-4
        end
    end
    println((; n, T, peak, kinetic, work))
    flush(stdout)
end

@testset "Exposure of successive cohorts" begin
    for n in ((7,), (7, 5), (7, 5, 3)), T in (Float32, Float64)
        @testset "$n $T" begin
            cooling(n, T)
            for kind in (:pairs, :photo)
                exposed(n, T, kind)
            end
        end
        GC.gc()
        CUDA.reclaim()
    end
end
