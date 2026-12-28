include("setup.jl")
const Q = Rational{BigInt}
const origin = (0.0, 1 / 4, -1 / 2)
const sheet = (1.0,)
function beam(T, n, velocity; ions = 2)
    es = [ParticleSet{1,T}(n; q, m = q < 0 ? 1 : ions) for q in (-1, 1)]
    for (k, p) in enumerate(es)
        p.x[1] .= T(1 / 4)
        p.weight .= T(1 / n)
        p.id .= ((k - 1) * n) .+ (1:n)
    end
    for c = 1:3
        es[1].v[c] .= T(velocity[c])
    end
    return es
end
function model(ps, T; opt...)
    grid = FourierGrid((2,), (one(T),))
    return init!(IonizingElectrostaticPIC(grid, ps; opt...), ps)
end
function moments(p, rows = eachindex(p.weight))
    mass = Q(p.m)
    P = ntuple(c -> sum(j -> mass * Q(p.weight[j]) * Q(p.v[c][j]), rows; init = Q(0)), 3)
    K = sum(j -> mass * Q(p.weight[j]) * sum(c -> Q(p.v[c][j])^2, 1:3) / 2, rows; init = Q(0))
    return (; P, K)
end
function report(name, n, obs, mean, var)
    z = (obs - mean) / sqrt(var / n)
    println((; name, n, obs, mean, z))
    @test abs(z) < 4.5
    return z
end

# Integral J_n(a) from q to infinity of r^n exp(-r^2/2 - ar).
function radial_integrals(a, q)
    a, q = big(a), big(q)
    z = (q + a) / sqrt(big(2))
    erf = 2 / sqrt(big(pi)) * sum(j -> (-1)^j * z^(2j + 1) / (factorial(big(j)) * (2j + 1)), 0:80)
    J0 = exp(a^2 / 2) * sqrt(big(pi) / 2) * (1 - erf)
    endpt = exp(-q^2 / 2 - a * q)
    J = [J0, endpt - a * J0]
    for n = 2:6
        push!(J, endpt * q^(n - 1) + (n - 1) * J[n-1] - a * J[n])
    end
    return J[[3, 5, 7]]
end
function warm(channel, n, T, seed)
    ion = channel === :thermal_ionization
    e, i = ps = beam(T, n, origin)
    s, W, σ, h = T(3 / 4), T(32), T(1 / 8), T(1 / 4)
    a = Float64(W * σ * s * h)
    mass = ion ? 3 : 4
    energy = T(3 / 2) * mass * W * s^2
    basic = (E_iz = s^2 / 2,)
    args = if ion
        (;
            basic...,
            neutral_inventory = W,
            cross_section = σ,
            rng = Xoshiro(seed),
            neutral_velocity = origin,
            neutral_thermal_energy = energy,
        )
    else
        elastic_neutral = (
            inventory = W,
            cross_section = σ,
            mass = mass,
            velocity = origin,
            thermal_energy = energy,
            rng = Xoshiro(seed),
        )
        (; basic..., neutral_inventory = 0, cross_section = 0, rng = Xoshiro(2), elastic_neutral)
    end
    st = model(ps, T; args...)
    stats = @timed step!(st, ps, h)
    d = electrostatic_diagnostics(st, ps)
    rng = Xoshiro(seed)
    ids = Int[]
    targets = NTuple{3,T}[]
    for j = 1:n
        u = ntuple(c -> T(origin[c]) + s * randn(rng, T), 3)
        R = sqrt(sum((origin .- Float64.(u)) .^ 2))
        ion && R <= s && continue
        rand(rng, T) < -expm1(-Float64(W * σ * h) * R) || continue
        push!(ids, j)
        push!(targets, u)
        if !ion
            rand(rng, T)
            rand(rng, T)
        end
    end
    M = Q(mass) * Q(W)
    P0 = map(v -> (M + 1) * Q(v), origin)
    K0 = (M + 1) * sum(x -> Q(x)^2, origin) / 2 + Q(energy)
    q = ion ? 1.0 : 0.0
    p, m2, m4 =
        Float64.(sqrt(big(2) / big(pi)) .* (radial_integrals(0.0, q) .- radial_integrals(a, q)))
    nm = string(channel, "_", T, "_", seed)
    if ion
        @test st.rng == rng
        @test nparticles(e) == nparticles(i) == n + length(ids)
        @test length(ids) == d.last_ionization.events
        @test sum(e.weight) == sum(i.weight) == 1 + length(ids) / n
        @test sum(e.weight) + d.neutral_remaining == 1 + W
        @test all(
            ((k, t),) -> all(c -> e.v[c][n+k] == i.v[c][n+k] == t[c], 1:3),
            enumerate(targets),
        )
        @test all(j -> any(c -> e.v[c][j] != origin[c], 1:3), ids)
        @test length(Set([e.id; i.id])) == 2 * nparticles(e)
        count = length(ids)
        mean_r2 = sum(u -> sum(abs2, Float64.(u) .- origin), targets) / (s^2 * n)
        pz = report(nm * "_hit", n, count / n, p, p * (1 - p))
        mz = report(nm * "_accepted_r2", n, mean_r2, m2, m4 - m2^2)
        if seed == 110061
            state = d.neutral_bath.remaining
            a1, b1 = moments(e), moments(i)
            @test map(+, a1.P, b1.P, state.momentum, d.last_ionization.recoil) == P0
            @test a1.K + b1.K + state.energy + d.neutral_bath.last.primary_lab_loss == K0
            @test d.last_ionization.binding == Q(s)^2 * count / (2 * n)
            @test abs(Float64(d.last_ionization.binding - d.last_ionization.kinetic_loss)) <
                  10eps(T)
            @test state.energy - sum(abs2, state.momentum) / (2state.mass) ==
                  state.thermal_energy >=
                  0
        end
    else
        @test st.elastic.rng == rng
        hit = findall(j -> any(c -> e.v[c][j] != origin[c], 1:3), 1:n)
        @test hit == ids
        count = length(ids)
        mean_r2 = sum(j -> sum(c -> (e.v[c][j] - origin[c])^2, 1:3), hit) / (s^2 * n)
        mu = mass / (1 + mass)
        mean_eff = 2mu^2 * m2
        pz = report(nm * "_hit", n, count / n, p, p * (1 - p))
        mz = report(nm * "_scattered_r2", n, mean_r2, mean_eff, (16 / 3) * mu^4 * m4 - mean_eff^2)
        if seed == 110061
            state = d.neutral_elastic.reservoir
            a1 = moments(e)
            @test map(+, a1.P, state.momentum) == P0
            @test a1.K + state.energy == K0
            @test state.energy - sum(abs2, state.momentum) / (2state.mass) ==
                  state.thermal_energy >=
                  0
            @test sum(e.weight) == sum(i.weight) == 1
        end
    end
    println((; nm, count, bytes = stats.bytes, seconds = stats.time, rng_verified = true))
    flush(stdout)
end

function impact(T, n, seed; edge = false)
    v = (0.0, 2.25, -0.5)
    e, i = ps = beam(T, n, v)
    if edge
        @assert n == 3
        e.v[2] .= [prevfloat(T(1.25)), T(1.25), nextfloat(T(1.25))]
    end
    W = 16
    binding = T(3 / 8)
    f = T(5 / 16)
    st = model(
        ps,
        T;
        neutral_inventory = W,
        neutral_velocity = origin,
        cross_section = 8,
        E_iz = binding,
        rng = Xoshiro(seed),
        impact_recoil = (neutral_mass = 3, electron_fraction = f),
    )
    b = moments(e)
    stats = @timed step!(st, ps, one(T))
    d = electrostatic_diagnostics(st, ps)
    k = edge ? 1 : n
    @test d.last_ionization.events == k
    @test nparticles(e) == nparticles(i) == k + n
    @test length(Set([e.id; i.id])) == 2 * (n + k)
    @test sum(Q, e.weight) == sum(Q, i.weight) == sum(Q, e.weight[1:n]) + Q(e.weight[1]) * k
    @test d.neutral_remaining == W - Q(e.weight[1]) * k
    @test iszero(d.last_ionization.birth_phase_energy)
    rng = Xoshiro(seed)
    for j = 1:k
        rand(rng, T)
    end
    incoming = Float64.(v)
    if edge
        incoming = (0.0, Float64(nextfloat(T(1.25))), -0.5)
        @test e.v[2][1:2] == [prevfloat(T(1.25)), T(1.25)]
    end
    E = Float64(Q(3 // 8) * sum(abs2, map(-, map(Q, incoming), map(Q, origin))) - Q(binding))
    cosines = zeros(k)
    maxscale = 0.0
    maxfit = 0.0
    for j = 1:k
        primary = ntuple(c -> Float64(e.v[c][edge ? 3 : j]), 3)
        secondary = ntuple(c -> Float64(e.v[c][n+j]), 3)
        ion = ntuple(c -> Float64(i.v[c][n+j]), 3)
        x = primary .- secondary
        y = (primary .+ secondary) ./ 2 .- ion
        rx = sqrt(sum(abs2, x))
        ry = sqrt(sum(abs2, y))
        x0 = ntuple(_ -> Float64(randn(rng, T)), 3)
        y0 = ntuple(_ -> Float64(randn(rng, T)), 3)
        errx = sqrt(sum(abs2, x .- x0 .* sqrt(4 * E * f / sum(abs2, x0))))
        erry = sqrt(sum(abs2, y .- y0 .* sqrt(2 * E * (1 - f) / sum(abs2, y0))))
        maxscale = max(maxscale, abs(rx^2 / 4 - f * E), abs(ry^2 / 2 - (1 - f) * E))
        maxfit = max(maxfit, errx, erry)
        cosines[j] = sum(x .* y) / (rx * ry)
    end
    @test st.rng == rng
    @test maxfit < 12eps(T)
    @test maxscale < 12eps(T) * sqrt(E)
    edge || report(string("Jacobi_", T, "_direction_correlation"), k, sum(cosines) / k, 0.0, 1 / 3)
    ledger = d.impact_recoil.last
    a, c = moments(e), moments(i)
    @test map(-, map(+, a.P, c.P), map(+, b.P, ledger.neutral_debit.momentum)) ==
          ledger.momentum_rounding
    @test a.K + c.K - b.K - ledger.neutral_debit.energy + ledger.binding ==
          ledger.electron_mode_rounding + ledger.ion_mode_rounding + ledger.lab_rounding
    @test maximum(abs, ledger.momentum_rounding) < 10eps(T)
    @test abs(a.K + c.K - b.K - ledger.neutral_debit.energy + ledger.binding) < 10eps(T)
    println((;
        T,
        n,
        seed,
        k,
        edge,
        maxfit,
        maxscale,
        energy_residual = Float64(a.K + c.K - b.K - ledger.neutral_debit.energy + ledger.binding),
        bytes = stats.bytes,
        seconds = stats.time,
    ))
    flush(stdout)
end
@testset "Analytic one-batch kinetic and exact ledger checks" begin
    for T in (Float32, Float64)
        for kind in (:thermal_ionization, :elastic)
            for seed = 110061:110063
                warm(kind, 8192, T, seed)
            end
        end
        impact(T, 3, 110065; edge = true)
        impact(T, 2048, 110066)
    end
end
