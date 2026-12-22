# Kinetic ions with isothermal electrons on a periodic sheared mesh.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = H._exact_rational

@testset "The map keeps the position under translations of any size" begin
    for T in (Float32, Float64)
        # The shift is A*sin(2pi*y/Ly), which is A/2 at y/Ly = 1/12.
        mesh = PeriodicShearGrid(FourierGrid((3, 3, 3), T.((4, 12, 4))); amplitude = T(1 / 2))
        @test all(isapprox.(to_cartesian(mesh, (1, 1, 2)), (5 / 4, 1, 2); atol = 4eps(T)))
        @test all(isapprox.(to_logical(mesh, (1, 1, 2)), (3 / 4, 1, 2); atol = 4eps(T)))
        # At y/Ly = 1/4 the shift is a whole number of periods. Adding it in floating point
        # would lose the position in the first case and overflow in the second.
        for (L, shift) in ((one(T), ldexp(one(T), precision(T))), (floatmax(T), floatmax(T)))
            mesh = PeriodicShearGrid(FourierGrid((3, 3, 3), (L, T(8), T(3))); amplitude = shift)
            point = (L / 4, T(2), zero(T))
            @test to_cartesian(mesh, point) == to_logical(mesh, point) == point
        end
    end
end

# The double-double shortcuts must return the exact value rounded once.
@testset "Particle and metric rates are rounded once from the exact value" begin
    rng = Xoshiro(0x5e)
    for T in (Float32, Float64)
        draw() = T(ldexp(rand(rng) - 0.5, rand(rng, -10:10)))
        vector() = ntuple(_ -> draw(), 3)
        once(value) = H._shear_round(T, value, "reference"; preserve_nonzero = true)
        function cross(v, B, c)
            j, k = mod1(c + 1, 3), mod1(c + 2, 3)
            return Q(v[j]) * Q(B[k]) - Q(v[k]) * Q(B[j])
        end
        shortcuts = 0
        for trial = 1:200
            charge, mass, v, B = draw(), abs(draw()), vector(), vector()
            # Every second field cancels the magnetic force to its last bits.
            E = iseven(trial) ? vector() : ntuple(c -> -T(cross(v, B, c)), 3)
            rate = H._sheared_lorentz_rate(charge, mass, E, v, B)
            @test rate == ntuple(c -> once(Q(charge) * (Q(E[c]) + cross(v, B, c)) / Q(mass)), 3)
            shortcuts += last(H._lorentz_row_certified(charge, mass, E[1], v[2], B[3], v[3], B[2]))
            u = iseven(trial) ? draw() : B[1] * v[2]
            @test H._shear_drift_rate(u, B[1], v[2]) == once(Q(u) - Q(B[1]) * Q(v[2]))
        end
        @test shortcuts >= 196
        # Products below the normal range leave the shortcut.
        tiny = 4floatmin(T)
        @test H._shear_drift_rate(tiny, one(T) / 2, tiny) == tiny / 2
        mesh = PeriodicShearGrid(FourierGrid((5, 5, 5), T.((5, 7, 5))); amplitude = T(0.3))
        for y in T.(0:0.37:7)
            _, cosine = sincospi(2 * (y / T(7)))
            slope = Q(mesh.amplitude) * Q(mesh.tau) * Q(cosine) / Q(T(7))
            @test H._shear_slope(mesh, y) == once(slope)
        end
    end
end

@testset "The divergence maxima equal those over all exact modes" begin
    rng = Xoshiro(0xd1)
    kvec = ntuple(d -> 2pi / d .* (-3:3), 3)
    function exact(hats)
        modes = map(CartesianIndices(hats[1])) do I
            k, z = ntuple(c -> Q(kvec[c][I[c]]), 3), ntuple(c -> hats[c][I], 3)
            parts = map(part -> abs(sum(c -> k[c] * Q(part(z[c])), 1:3)), (real, imag))
            maximum(parts), sum(c -> abs(k[c]) * max(abs(Q(real(z[c]))), abs(Q(imag(z[c])))), 1:3)
        end
        return maximum(first, modes), maximum(last, modes)
    end
    for scale in (1.0, floatmin(), sqrt(floatmax()), 0.0), solenoidal in (false, true)
        a = ntuple(_ -> scale .* randn(rng, ComplexF64, 7, 7, 7), 3)
        curl(c, I) = kvec[mod1(c + 1, 3)][I[mod1(c + 1, 3)]] * a[mod1(c + 2, 3)][I] -
                     kvec[mod1(c + 2, 3)][I[mod1(c + 2, 3)]] * a[mod1(c + 1, 3)][I]
        hats = solenoidal ? ntuple(c -> curl.(c, CartesianIndices(a[1])), 3) : a
        @test H._sheared_divergence_maxima(hats, kvec) == exact(hats)
    end
end

# A circularly polarized wave exp(i*(k*z + w*t)) along a unit guide field, with magnetic
# amplitude b and ion velocity u. Each plane of constant z moves as a whole, so the
# transverse sums of the particle shape stay one. Along z, a deposition or a gather
# multiplies the wave by a = (3 + cos(2pi/nz))/4. Faraday's law and the Lorentz force give
#
#     w*b = k^2*b + k*a*u,    w*u = k*a*b + (a^2 - 1)*u.
#
# The equations are linear in the wave, so one RK4 step multiplies it by
# 1 + z + z^2/2 + z^3/6 + z^4/24 with z = i*w*h.
const LENGTHS, SHEAR, FIELD = (3.0, 3.0, 5.0), 1 / 4, 1 / 8
const K, SHAPE = 2pi / LENGTHS[3], (3 + cospi(2 / 5)) / 4
const FREQUENCY = (K^2 + SHAPE^2 - 1 + hypot(K^2 + SHAPE^2 - 1, 2K)) / 2
const SPEED = FIELD * K * SHAPE / (FREQUENCY + 1 - SHAPE^2)

wave_mesh() = PeriodicShearGrid(FourierGrid((3, 3, 5), LENGTHS); amplitude = SHEAR)

# Two populations of equal charge-to-mass ratio carry half of the charge each. `turn`
# rotates the ion velocity against the field.
function wave(; turn = 1)
    mesh = wave_mesh()
    species = [ParticleSet{3,Float64}(45; q, m = q) for q = 1:2]
    for p in species
        load_sheared_uniform!(p, mesh; number_density = 1 / 2p.q)
    end
    # The longitudinal field is zero, so the divergence test needs an absolute tolerance.
    st = ShearedPeriodicHybridPIC(mesh, species; Te = 0, div_atol = 1024eps())
    for (i, I) in enumerate(CartesianIndices((3, 3, 5)))
        slope = 2pi * SHEAR / LENGTHS[2] * cospi(2 * (I[2] - 1) / 3)
        phase = cispi(2 * (I[3] - 1) / 5)
        st.beta[1][I] = FIELD * (real(phase) - slope * imag(phase))
        st.beta[2][I] = FIELD * imag(phase)
        for p in species
            p.v[1][i], p.v[2][i] = SPEED .* reim(turn * phase)
        end
    end
    init!(st, species)
    return st, species
end

@testset "A circular wave follows its discrete dispersion relation" begin
    st, species = wave()
    start = map(p -> map(copy, p.x), species)
    h = 1 / 4
    step!(st, species, h)
    z = im * FREQUENCY * h
    growth = 1 + z + z^2 / 2 + z^3 / 6 + z^4 / 24
    @test (st.time, st.step, st.last_dt) == (h, 1, h)
    @test maximum(abs, st.fields.n .- 1) <= 64eps()
    for (i, I) in enumerate(CartesianIndices(st.g.n))
        phase = cispi(2 * (I[3] - 1) / 5)
        @test abs(complex(st.fields.B[1][I], st.fields.B[2][I]) - FIELD * growth * phase) <= 64eps()
        @test abs(st.fields.B[3][I] - 1) <= 64eps()
        moved = SPEED * phase * (growth - 1) / (im * FREQUENCY)
        for (p, x) in zip(species, start)
            @test abs(complex(p.v[1][i], p.v[2][i]) - SPEED * growth * phase) <= 64eps()
            @test max(abs(p.v[3][i]), abs(p.x[3][i] - x[3][i])) <= 64eps()
            @test abs(rem(p.x[2][i] - x[2][i] - imag(moved), LENGTHS[2], RoundNearest)) <= 64eps()
            # The x displacement passes through the curved map, which RK4 integrates with an
            # error near (w*h)^5/120 of the excursion u/w.
            physical(x, y) = x + SHEAR * sinpi(2y / LENGTHS[2])
            dx = physical(p.x[1][i], p.x[2][i]) - physical(x[1][i], x[2][i]) - real(moved)
            @test abs(rem(dx, LENGTHS[1], RoundNearest)) <= 1e-4
        end
    end
end

@testset "Diagnostics give the energy, charge and work of the wave" begin
    # With the velocity a quarter turn ahead, the field does work on the ions.
    st, species = wave(; turn = im)
    volume = prod(LENGTHS)
    report = sheared_hybrid_diagnostics(st, species)
    @test report.energy.magnetic ≈ volume * (1 + FIELD^2) / 2 rtol = 64eps()
    @test report.energy.kinetic ≈ volume * SPEED^2 / 2 rtol = 64eps()
    @test report.charge ≈ [volume / 2, volume / 2] rtol = 64eps()
    @test maximum(abs, report.momentum) <= 64eps() * volume
    @test report.mean_beta[3] == 1 && report.mean_cross_section_flux[3] ≈ 9
    @test report.quadrature_volume_defect == 0 && report.range_resolved
    work = K * FIELD * SHAPE * SPEED
    for current in (st.fields.Ji, st.fields.J)
        @test sum(sum(current[c] .* st.fields.E[c]) for c = 1:3) / 45 ≈ work rtol = 256eps()
    end
    @test abs(report.ion_work_pairing_defect) <= 256eps() * work * volume
    @test abs(report.magnetic_curl_work_defect) <= 256eps() * work * volume
end

@testset "Restart, rejected steps and invalid input" begin
    check_restart(
        wave,
        (st, species) -> step!(st, species, 1 / 8);
        refused = [
            "clock" => state -> merge(state, (; time = 2.0, last_dt = 3.0)),
            "configuration" => state -> merge(state, (; configuration = nothing)),
            "density" => state -> (state.fields.n[1] = 2; state),
            "refresh gate" => state -> (state.fields.E[1][1] = 2; state),
        ],
    )
    st, species = wave()
    before = saved_state(st, species)
    step!(st, species, 0)
    @test isempty(differences(saved_state(st, species), before))
    check_rejected(() -> step!(st, species, -1 / 8), "nonnegative", st, species)
    check_rejected(() -> step!(st, species, Inf), "finite", st, species)

    function uniform(; q = 1, options...)
        ions = ParticleSet{3,Float64}(45; q)
        return load_sheared_uniform!(ions, wave_mesh(); number_density = 1, options...)
    end
    model(ions; Te = 0, options...) = ShearedPeriodicHybridPIC(wave_mesh(), ions; Te, options...)
    idle, weightless = model([uniform()]), uniform()
    weightless.weight .= 0
    divergent, _ = wave()
    divergent.beta[3][1] = 2
    # The only nonzero product, of a tiny drift and a tiny field, is subnormal.
    tiny = sqrt(floatmin()) / 1024
    lost = model([uniform(; velocity = (tiny, 0, 0))]; B0 = (0, 0, tiny))
    check_inputs(
        "odd grid sizes" => () -> PeriodicShearGrid(FourierGrid((4, 5, 5), LENGTHS); amplitude = 0),
        "survive conversion" =>
            () -> PeriodicShearGrid(FourierGrid((3, 3, 3), (1f0, 1f0, 1f0)); amplitude = 1e-60),
        "existing particles" => () -> uniform(; particles_per_axis = 2),
        "finite positive stored" => () -> uniform(; q = -1),
        "at least one population" => () -> model(ParticleSet{3,Float64}[]),
        "positive full-f charge" => () -> model([weightless]),
        "initialize" => () -> step!(idle, idle.owners, 1 / 8),
        "divergence gate" => () -> init!(divergent),
        "underflows" => () -> init!(lost),
    )
    # Beside a normal product, an underflowing one does not reduce the accuracy of -u x B.
    mixed = init!(model([uniform(; velocity = (tiny, 0, 1 / 8))]; B0 = (1, 0, tiny)))
    @test maximum(abs, mixed.fields.E[2] .+ 1 / 8) <= 128eps()
end
