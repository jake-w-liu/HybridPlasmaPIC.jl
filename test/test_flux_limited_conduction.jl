module FluxLimitedConductionTests
using HybridPlasmaPIC, LinearAlgebra, Random, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# Independent real four-point Fourier matrix rows. Write the odd derivative
# and positive Nyquist projector directly without an FFT or production helper.
function reference_row(a, I::CartesianIndex{D}, d, g, nyquist) where {D}
    point(j) = CartesianIndex(ntuple(c -> c == d ? j : I[c], D))
    if nyquist
        return abs(Q(g.kfull[d][3])) *
               (a[point(1)] - a[point(2)] + a[point(3)] - a[point(4)]) *
               (isodd(I[d]) ? 1 : -1) / 4
    end
    return Q(g.kfull[d][2]) * (a[point(mod1(I[d] + 1, 4))] - a[point(mod1(I[d] - 1, 4))]) / 2
end

function reference(p, n, g::FourierGrid{D}, c) where {D}
    θ = Q.(p) ./ Q.(n)
    rows = CartesianIndices(g.n)
    gradient = ntuple(j -> map(I -> reference_row(θ, I, mod1(j, D), g, j > D), rows), 2D)
    flux = setprecision(BigFloat, 192) do
        κ = BigFloat(c.κ)
        mobility = map(rows) do I
            temperature = BigFloat(θ[I])
            k =
                c.conductivity === :spitzer ?
                κ * (temperature / BigFloat(c.reference_temperature))^(BigFloat(5) / 2) : κ
            cap = BigFloat(c.α) * BigFloat(p[I]) * sqrt(temperature / BigFloat(c.electron_mass))
            magnitude = sqrt(sum(j -> BigFloat(gradient[j][I])^2, eachindex(gradient)))
            Q(k / (1 + k * magnitude / cap))
        end
        map(channel -> -mobility .* channel, gradient)
    end
    return map(rows) do I
        sum(
            d -> reference_row(flux[D+d], I, d, g, true) - reference_row(flux[d], I, d, g, false),
            1:D,
        )
    end
end

@testset "Original quotient, joint flux and projected entropy" begin
    for T in (Float32, Float64), law in (:constant, :spitzer)
        g = FourierGrid((4, 4), (T(4), T(4)))
        c = FluxLimitedConductingElectrons{T}(
            2;
            kappa = 3 / 8,
            electron_mass = 1 / 2,
            alpha = 1 / 4,
            conductivity = law,
            reference_temperature = 3 / 2,
        )
        # Both axes have odd and Nyquist content and exercise the common cap.
        # The small non-dyadic perturbation comes from the actual density.
        wave = T[2, -1, 2, -3]
        n = map(I -> T(3 + mod(sum(Tuple(I)), 3)), CartesianIndices(g.n))
        pe = map(CartesianIndices(g.n)) do I
            n[I] * (1 + (wave[I[1]] + wave[I[2]]) / 32) + T(1 / 256)
        end
        θ = H._conduction_quotient!(zeros(Q, g.n), pe, n, g)
        @test θ == Q.(pe) ./ Q.(n)
        actual = zeros(Q, g.n)
        work = H._conduction_storage(g, c)
        report =
            H._flux_limited_conduction!(actual, θ, one(Q), c, pe, nothing, work, g; budget = true)
        direct = reference(pe, n, g, c)
        @test norm(Float64.(actual - direct), Inf) <=
              1024eps(T) * max(norm(Float64.(direct), Inf), 1)
        @test iszero(sum(actual))
        @test report.entropy_bracket == sum(actual ./ θ) > 0
        @test 0 < report.max_constitutive_cap_fraction_squared <= 1
        @test 0 < report.max_prepared_cap_fraction_squared <= 1
        @test all(x -> x >= 0, work.cap_remaining)
    end
    # A native classical flux with a fourfold gradient overflows in both
    # precisions. The complete harmonic mobility remains finite and bounded.
    for T in (Float32, Float64)
        κ = Q(floatmax(T))
        u = BigInt(1) // (BigInt(1) << precision(T))
        a = H._flux_mobility(T, κ, κ^2, Q(16), one(Q), false, u)
        @test (1 - 16u) / 4 <= a <= 1 // 4
    end
end

@testset "Projected entropy rejection preserves the caller's source" begin
    g = FourierGrid((4,), (4.0,))
    c = FluxLimitedConductingElectrons(2; kappa = 1 / 4, electron_mass = 1, alpha = 1)
    # The even Fourier projector has the same sign for Θ and 1/Θ.
    # The two odd-index spatial rows have zero odd derivative and relatively
    # high capacities. The remaining two rows have cap 1/512, so they cannot
    # compensate the negative entropy contribution of the Nyquist channel.
    θ = Q[1, 4, 16, 4]
    pe = [1.0, 1 / 1024, 16.0, 1 / 1024]
    actual = Q[1, 2, 3, 4]
    work = H._conduction_storage(g, c)
    @test_throws ArgumentError("projected electron conductive source decreases entropy") (H._flux_limited_conduction!(
        actual,
        θ,
        one(Q),
        c,
        pe,
        nothing,
        work,
        g,
    ))
    @test actual == Q[1, 2, 3, 4]
end

function fixture(closure; ηH = 0.0)
    g = FourierGrid((4,), (4.0,))
    ps = ParticleSet{1,Float64}(4)
    ps.x[1] .= 0:3
    ps.weight .= 1
    st = HybridStepper(g, HybridModel(closure; η = 1 / 256, ηH, nfloor = 1 / 2), NGP(), 4)
    st.fields.pe .= [1.0625, 0.96875, 1.0625, 0.90625]
    st.fields.B[3] .= [1.0, 1.03125, 1.0, 0.96875]
    return st, ps
end

snapshot(st, ps) = deepcopy((
    fields = H._hybrid_field_state(st.fields),
    force = st.pressure_work.Eforce,
    particles = H._checkpoint_particle_state(ps),
    clock = (st.time[], st.step[], st.last_dt[]),
))

@testset "Pressure evolution and policy-4 restoration" begin
    for (law, ηH) in ((:constant, 0.0), (:spitzer, 1 / 128))
        closure(k) =
            FluxLimitedConductingElectrons(2; kappa = k, electron_mass = 1 / 2, conductivity = law)
        st, ps = fixture(closure(1 / 32); ηH)
        init!(st, ps)
        before = snapshot(st, ps)
        step!(st, ps, 1 / 512; NB = 2)
        @test st.fields.pe != before.fields.pe
        d = electron_conduction_diagnostics(st, ps)
        @test d.entropy_domain === :positive
        @test d.internal_energy_rate == 0
        @test d.entropy_rate == d.entropy_target + d.entropy_chain_defect + d.entropy_adjoint_defect
        @test d.entropy_rate >= 0 && d.max_prepared_cap_fraction_squared <= 1
        mktempdir() do dir
            raw, archive = joinpath(dir, "state.bin"), joinpath(dir, "state.hpr")
            save_checkpoint(raw, st, ps)
            archive_run(archive, st, ps; rng_seed = 17)
            r, rp = fixture(closure(0); ηH)
            a, ap = fixture(closure(0); ηH)
            load_checkpoint!(r, rp, raw)
            load_archive!(a, ap, archive)
            @test r.model.closure.κ == a.model.closure.κ == st.model.closure.κ
            bad = merge(H._checkpoint_state(st, ps), (conduction_admission = :unknown,))
            saved = snapshot(r, rp)
            @test_throws ArgumentError H._restore_checkpoint_state!(r, rp, bad)
            @test isequal(snapshot(r, rp), saved)
            step!(st, ps, 1 / 1024)
            step!(r, rp, 1 / 1024)
            step!(a, ap, 1 / 1024)
            @test isequal(snapshot(st, ps), snapshot(r, rp))
            @test isequal(snapshot(st, ps), snapshot(a, ap))
        end

        # Zero activity retains the old arithmetic, including mixed-cold input.
        z, zp = fixture(closure(0); ηH)
        r, rp = fixture(TransportElectrons(2); ηH)
        z.fields.pe[1] = r.fields.pe[1] = 0
        init!(z, zp)
        init!(r, rp)
        @test electron_conduction_diagnostics(z, zp).entropy_domain === :inactive
        fill!(z.fields.pe, 1)
        fill!(r.fields.pe, 1)
        # Regenerate the carried force after reseeding the comparison state.
        init!(z, zp)
        init!(r, rp)
        step!(z, zp, 1 / 1024)
        step!(r, rp, 1 / 1024)
        @test isequal(snapshot(z, zp), snapshot(r, rp))
    end
end

@testset "Actual stage substep rejection and valid retry" begin
    c = FluxLimitedConductingElectrons(2; kappa = 1024, electron_mass = 1 / 2)
    st, ps = fixture(c)
    init!(st, ps)
    before = snapshot(st, ps)
    @test recommended_dt(st) < 1 / 1024
    @test_throws ArgumentError(
        "electron conduction substep violates the strict pure-diffusion RK4 bound",
    ) (step!(st, ps, 1 / 1024))
    @test isequal(snapshot(st, ps), before)
    step!(st, ps, 1 / 65536)
    @test st.step[] == 1

    cold, particles = fixture(c)
    cold.fields.pe .= 0
    init!(cold, particles)
    @test electron_conduction_diagnostics(cold, particles).entropy_domain === :cold
    cold.fields.pe[1] = 1
    before = snapshot(cold, particles)
    @test_throws ArgumentError init!(cold, particles)
    @test isequal(snapshot(cold, particles), before)
end

@testset "Fixed collisional electron mass" begin
    c = FluxLimitedConductingElectrons(; kappa = 1 / 64, electron_mass = 1 / 2)
    st, ps = fixture(c)
    opts = (
        dt = 1 / 1024,
        rng = Xoshiro(36),
        coulomb_log = 0.0,
        epsilon0 = 1.0,
        weight_to_number = 1.0,
    )
    @test_throws ArgumentError CollisionalHybridStepper(
        st,
        [ps];
        opts...,
        electron_ion = ElectronIonThermalExchange(; electron_mass = 1 / 4, coulomb_log = 0.0),
    )
    species = [ps]
    coll = CollisionalHybridStepper(
        st,
        species;
        opts...,
        electron_ion = ElectronIonThermalExchange(; electron_mass = 1 / 2, coulomb_log = 0.0),
    )
    init!(coll, species)
    step!(coll, species, opts.dt)
    @test st.step[] == 1
end
function tensor_reference(pe, theta, B, c, g::FourierGrid{D}; omit_transverse = false) where {D}
    rows = CartesianIndices(g.n)
    flux = setprecision(BigFloat, 192) do
        map(rows) do pos
            unit = BigFloat[B[j][pos] for j = 1:3]
            unit /= norm(unit)
            tensor =
                BigFloat(c.κ_perpendicular) * Matrix{BigFloat}(LinearAlgebra.I, 3, 3) +
                (BigFloat(c.κ_parallel) - BigFloat(c.κ_perpendicular)) * (unit * unit')
            gradient = BigFloat[d <= D ? reference_row(theta, pos, d, g, false) : 0 for d = 1:3]
            odd = tensor * gradient
            nyquist = BigFloat[tensor[d, d] * reference_row(theta, pos, d, g, true) for d = 1:D]
            cap =
                BigFloat(c.α) *
                BigFloat(pe[pos]) *
                sqrt(BigFloat(theta[pos]) / BigFloat(c.electron_mass))
            physical = omit_transverse ? odd[1:D] : odd
            scale = 1 / (1 + sqrt(sum(abs2, physical) + sum(abs2, nyquist)) / cap)
            Q.(-scale .* vcat(odd[1:D], nyquist))
        end
    end
    channels = ntuple(j -> map(v -> v[j], flux), 2D)
    return map(rows) do pos
        sum(
            d ->
                reference_row(channels[D+d], pos, d, g, true) -
                reference_row(channels[d], pos, d, g, false),
            1:D,
        )
    end
end

@testset "Tensor saturation includes physical flux outside the grid dimensions" begin
    for T in (Float32, Float64)
        g = FourierGrid((4, 4), (T(4), T(4)))
        c = FieldAlignedFluxLimitedConductingElectrons{T}(
            2;
            κ_parallel = 2,
            κ_perpendicular = 1 / 2,
            electron_mass = 1 / 2,
            alpha = 1 / 32,
        )
        wave = T[2, -1, 2, -3]
        pe = map(I -> 1 + (wave[I[1]] + wave[I[2]]) / 64, CartesianIndices(g.n))
        theta = Q.(pe)
        B = (
            map(I -> 1 + T(I[1] - 1) / 16, CartesianIndices(g.n)),
            map(I -> T(1 / 2) - T(I[2] - 1) / 32, CartesianIndices(g.n)),
            fill(T(2), g.n),
        )
        work = H._conduction_storage(g, c)
        actual = zeros(Q, g.n)
        report =
            H._flux_limited_conduction!(actual, theta, one(Q), c, pe, B, work, g; budget = true)
        reference = tensor_reference(pe, theta, B, c, g)
        truncated = tensor_reference(pe, theta, B, c, g; omit_transverse = true)
        numerical_error = norm(Float64.(actual - reference), Inf)
        @test numerical_error <= 1024eps(T) * max(norm(Float64.(reference), Inf), 1)
        @test norm(Float64.(reference - truncated), Inf) > 8 * numerical_error
        @test iszero(sum(actual)) && report.entropy_bracket == sum(actual ./ theta) > 0
        @test report.dissipation > 0 && 0 < report.max_prepared_cap_fraction_squared <= 1
        reversed = zeros(Q, g.n)
        H._flux_limited_conduction!(reversed, theta, one(Q), c, pe, map(a -> -a, B), work, g)
        @test reversed == actual

        # A parallel-only tensor can have identically zero heat flux even
        # with a nonzero perpendicular temperature gradient and Nyquist.
        parallel =
            FieldAlignedFluxLimitedConductingElectrons{T}(2; κ_parallel = 2, electron_mass = 1 / 2)
        outofplane = (zeros(T, g.n), zeros(T, g.n), fill(T(2), g.n))
        zero_flux = zeros(Q, g.n)
        H._flux_limited_conduction!(zero_flux, theta, one(Q), parallel, pe, outofplane, work, g)
        @test all(iszero, zero_flux)
    end
end

@testset "Tensor pressure lifecycle, exact isotropic limit and policy 5" begin
    coeffs = (electron_mass = 1 / 2, alpha = 1 / 16)
    equal = FieldAlignedFluxLimitedConductingElectrons(
        2;
        κ_parallel = 1 / 32,
        κ_perpendicular = 1 / 32,
        coeffs...,
    )
    iso = FluxLimitedConductingElectrons(2; kappa = 1 / 32, coeffs...)
    st, ps = fixture(equal)
    rs, rp = fixture(iso)
    init!(st, ps)
    init!(rs, rp)
    step!(st, ps, 1 / 1024)
    step!(rs, rp, 1 / 1024)
    @test isequal(snapshot(st, ps), snapshot(rs, rp))
    @test H._checkpoint_state(rs, rp).conduction_policy_version === 4
    @test H._checkpoint_state(st, ps).conduction_policy_version === 5

    c = FieldAlignedFluxLimitedConductingElectrons(
        2;
        κ_parallel = 1 / 4,
        κ_perpendicular = 1 / 16,
        coeffs...,
    )
    st, ps = fixture(c; ηH = 1 / 128)
    st.fields.B[1] .= 1
    init!(st, ps)
    original_work = st.pressure_work.conduction
    before = snapshot(st, ps)
    step!(st, ps, 1 / 1024; NB = 2)
    @test before.fields.pe != st.fields.pe && before.fields.B != st.fields.B
    d = electron_conduction_diagnostics(st, ps)
    @test iszero(d.internal_energy_rate) && d.entropy_rate > 0
    @test d.entropy_rate == d.entropy_target + d.entropy_chain_defect + d.entropy_adjoint_defect

    saved = deepcopy(H._checkpoint_state(st, ps))
    invalid_B = ntuple(_ -> zeros(Float64, st.g.n), 3)
    stable = snapshot(st, ps)
    @test_throws ArgumentError("unequal conductivities require nonzero magnetic direction") (H._restore_checkpoint_state!(
        st,
        ps,
        merge(saved, (B = invalid_B,)),
    ))
    @test isequal(snapshot(st, ps), stable)
    @test_throws ArgumentError H._restore_checkpoint_state!(
        st,
        ps,
        merge(saved, (conduction_direction = :wrong,)),
    )
    @test isequal(snapshot(st, ps), stable)
    mktempdir() do dir
        raw, archive = joinpath(dir, "tensor.bin"), joinpath(dir, "tensor.hpr")
        save_checkpoint(raw, st, ps)
        archive_run(archive, st, ps; rng_seed = 17)
        zero_c = FieldAlignedFluxLimitedConductingElectrons(2; κ_parallel = 0, coeffs...)
        r, rp = fixture(zero_c; ηH = 1 / 128)
        a, ap = fixture(zero_c; ηH = 1 / 128)
        load_checkpoint!(r, rp, raw)
        load_archive!(a, ap, archive)
        step!(st, ps, 1 / 2048)
        step!(r, rp, 1 / 2048)
        step!(a, ap, 1 / 2048)
        @test isequal(snapshot(st, ps), snapshot(r, rp))
        @test isequal(snapshot(st, ps), snapshot(a, ap))
    end
    @test st.pressure_work.conduction === original_work
end

end
