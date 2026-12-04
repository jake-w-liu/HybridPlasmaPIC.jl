module MetalHybridResistiveTests
using HybridPlasmaPIC, Test
import Serialization

# Resident Metal hybrid Ohmic (η J) and hyper-resistive (-ηH ∇²J) terms.
#
# Oracle: at-rest lattice ions, Te = 0, Bx = 0 and transverse modes
# By = δ cos(k_a x), Bz = δ sin(k_b x). The Hall field J × B/n is then purely
# axial, so each transverse mode obeys ∂t B = η ∇²B - ηH ∇⁴B and decays as
# δ exp(-(η k² + ηH k⁴) t). Ion feedback enters the transverse field only at
# O(δ³) (relative O(δ²) ≈ 1e-5 here), far below the 2e-4 tolerance.

# The pre-schema-3 snapshot configuration, written out field by field in its
# original order: it has no `eta` or `etaH` keys.
legacy_configuration(cfg) = (
    n = cfg.n,
    L = cfg.L,
    dx = cfg.dx,
    dt = cfg.dt,
    NB = cfg.NB,
    Te = cfg.Te,
    nfloor = cfg.nfloor,
    original_nfloor = cfg.original_nfloor,
    species = cfg.species,
    half_kick = cfg.half_kick,
    spectral = cfg.spectral,
    coupling = cfg.coupling,
    motion = cfg.motion,
)

# Fourier amplitude of cos/sin mode m (0 < m < N/2) on collocated nodes.
function mode_amplitude(f, m, trig)
    N = length(f)
    total = 0.0
    for j = 1:N
        total += Float64(f[j]) * trig(2π * m * (j - 1) / N)
    end
    return 2total / N
end

transverse_field(N, δ, ma, mb) = (
    zeros(Float32, N),
    Float32[δ * cos(2π * ma * (j - 1) / N) for j = 1:N],
    Float32[δ * sin(2π * mb * (j - 1) / N) for j = 1:N],
)

state_record(s) = (
    s.schema,
    s.configuration,
    s.time,
    s.step,
    s.velocity_phase,
    s.velocity_offset,
    s.fields,
    s.species,
)

ideal_model() = HybridModel(IsothermalElectrons(0.0f0); nfloor = 1e-8)
resistive_model() = HybridModel(IsothermalElectrons(0.0f0); η = 1e-2, ηH = 1e-4, nfloor = 1e-8)

# Metal is a weak dependency; these tests run through test/run_metal_backend.jl.
if Sys.isapple() && Base.find_package("Metal") !== nothing
    import Metal
    metal_ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICMetalExt)

    @testset "Metal hybrid resistive admission and legacy schema binding (host)" begin
        @test metal_ext !== nothing
        L = Float32(2π)
        owners = [ParticleSet{1,Float32}(4; q = 1.0f0, m = 1.0f0)]
        configure(model; n = 16, Lx = L, shape = CIC()) =
            metal_ext._mhy_configuration(n, Lx, model, owners, 0.05f0, 2, shape)

        cfg, _, modes, full = configure(resistive_model())
        @test keys(cfg)[6:8] == (:Te, :eta, :etaH)
        @test cfg.eta === Float32(1e-2)
        @test cfg.etaH === Float32(1e-4)
        @test length(full) == 16
        @test isapprox(full[2], 2π / L; rtol = 4eps(Float32))
        # The Laplacian table keeps the Nyquist wavenumber π/dx that the
        # first-derivative table zeroes.
        @test isapprox(full[9], π * 16 / L; rtol = 4eps(Float32))
        @test iszero(modes[9])

        ideal = first(configure(ideal_model()))
        @test ideal.eta === 0.0f0 && ideal.etaH === 0.0f0
        # Positional construction may carry signed zeros; they normalize to +0.
        signed_zero = HybridModel(IsothermalElectrons(0.0f0), -0.0, -0.0, 1e-8, 0.0)
        @test isequal(first(configure(signed_zero)), ideal)

        rejected = (
            HybridModel(IsothermalElectrons(0.0f0); de2 = 1e-3, nfloor = 1e-8),
            HybridModel(IsothermalElectrons(0.0f0); η = 1e-50, nfloor = 1e-8),
            HybridModel(IsothermalElectrons(0.0f0); ηH = 1e-40, nfloor = 1e-8),
            HybridModel(IsothermalElectrons(0.0f0); η = 1e39, nfloor = 1e-8),
            HybridModel(IsothermalElectrons(0.0f0), -1e-2, 0.0, 1e-8, 0.0),
            HybridModel(IsothermalElectrons(0.0f0), 0.0, -1e-4, 1e-8, 0.0),
        )
        for model in rejected
            @test_throws ArgumentError configure(model)
        end
        # (π/dx)² overflows Float32 for this two-node grid: only a nonzero ηH
        # needs the squared wavenumber.
        tiny = 1.0f-19
        @test_throws ArgumentError configure(resistive_model(); n = 2, Lx = tiny)
        ohmic = HybridModel(IsothermalElectrons(0.0f0); η = 1e-2, nfloor = 1e-8)
        @test first(configure(ohmic; n = 2, Lx = tiny)).etaH === 0.0f0
        # On this four-node grid every wavenumber is a normal Float32, but
        # (π/dx)² ≈ 1.6e-58 underflows to zero and must also be rejected.
        huge = 1.0f30
        @test_throws ArgumentError configure(resistive_model(); n = 4, Lx = huge)
        @test first(configure(ohmic; n = 4, Lx = huge)).etaH === 0.0f0

        for (shape, current, legacy, other) in ((CIC(), 3, 1, 2), (TSC(), 4, 2, 1))
            zero_cfg = first(configure(ideal_model(); shape))
            eta_cfg = first(configure(resistive_model(); shape))
            old = legacy_configuration(zero_cfg)
            check = metal_ext._mhy_saved_configuration
            @test check(current, zero_cfg, zero_cfg, shape) === nothing
            @test check(current, eta_cfg, eta_cfg, shape) === nothing
            @test check(legacy, old, zero_cfg, shape) === nothing
            # A legacy record cannot carry nonzero coefficients.
            @test_throws ArgumentError check(legacy, legacy_configuration(eta_cfg), eta_cfg, shape)
            @test_throws ArgumentError check(current, old, zero_cfg, shape)
            @test_throws ArgumentError check(legacy, zero_cfg, zero_cfg, shape)
            @test_throws ArgumentError check(current, zero_cfg, eta_cfg, shape)
            @test_throws ArgumentError check(other, old, zero_cfg, shape)
            @test_throws ArgumentError check(current + 2, zero_cfg, zero_cfg, shape)
        end
    end

    if Metal.functional()
        prepare_gpu_backend!(Val(:metal))

        device(a::Vector{T}) where {T} = Metal.MtlArray{T,1,Metal.PrivateStorage}(a)
        function lattice_ions(L, count)
            host = ParticleSet{1,Float32}(count; q = 1.0f0, m = 1.0f0)
            load_lattice!(host, (0.0f0,), (L,), (count,))
            fill!(host.weight, L / count)
            return ParticleSet{1,Float32}(
                map(device, host.x),
                map(device, host.v),
                device(host.weight),
                device(host.id),
                device(host.tag),
                host.q,
                host.m,
            )
        end

        N, L, δ = 32, Float32(2π), 1.0e-3
        make(model, shape; ma = 1, mb = 4) = metal_hybrid_stepper(
            (N,),
            (L,),
            model,
            lattice_ions(L, 4N);
            dt = 0.05f0,
            NB = 2,
            shape,
            B = transverse_field(N, δ, ma, mb),
        )

        @testset "Metal hybrid packed Laplacian keeps Nyquist and polarizations" begin
            st = make(resistive_model(), CIC())
            nyquist = Float32[isodd(j) ? 1 : -1 for j = 1:N]
            wave = Float32[cos(2π * 3 * (j - 1) / N) for j = 1:N]
            out_real, out_imaginary = device(zeros(Float32, N)), device(zeros(Float32, N))
            fill!(st.flag, UInt32(0))
            metal_ext._mhy_laplacian!(st, out_real, out_imaginary, device(nyquist), device(wave))
            Metal.synchronize()
            @test iszero(only(Array(st.flag)))
            kN, k3 = π * N / Float64(L), 2π * 3 / Float64(L)
            @test isapprox(Float64.(Array(out_real)), -kN^2 .* nyquist; rtol = 1e-5)
            @test isapprox(Float64.(Array(out_imaginary)), -k3^2 .* wave; rtol = 1e-5)
        end

        wavenumber(m) = 2π * m / Float64(L)
        eta, etaH = Float64(Float32(1e-2)), Float64(Float32(1e-4))
        decay(m, t) = δ * exp(-(eta * wavenumber(m)^2 + etaH * wavenumber(m)^4) * t)
        # Modes that neither polarization's initial mode feeds at linear order.
        foreign(By, Bz) =
            ((By, 1, sin), (By, 4, sin), (By, 4, cos), (Bz, 1, cos), (Bz, 1, sin), (Bz, 4, cos))

        for shape in (CIC(), TSC())
            label = nameof(typeof(shape))
            @testset "Metal hybrid resistive decay matches the analytic rate ($label)" begin
                st = make(resistive_model(), shape)
                for block = 1:2
                    for _ = 1:20
                        step!(st)
                    end
                    s = metal_hybrid_host_snapshot(st)
                    t = Float64(s.time)
                    By, Bz = s.fields.B[2], s.fields.B[3]
                    @test isapprox(mode_amplitude(By, 1, cos), decay(1, t); rtol = 2e-4)
                    @test isapprox(mode_amplitude(Bz, 4, sin), decay(4, t); rtol = 2e-4)
                    for (field, m, trig) in foreign(By, Bz)
                        @test abs(mode_amplitude(field, m, trig)) <= 2e-4 * δ
                    end
                    @test all(iszero, s.fields.B[1])
                end
                # ηH alone changes the k = 4 amplitude by about 5%, so the
                # hyper-resistive term is resolved well beyond the tolerance.
                s = metal_hybrid_host_snapshot(st)
                ohmic_only = δ * exp(-eta * wavenumber(4)^2 * Float64(s.time))
                @test abs(mode_amplitude(s.fields.B[3], 4, sin) / ohmic_only - 1) > 1e-2
            end

            @testset "Metal hybrid resistive raw and archive restart ($label)" begin
                st = make(resistive_model(), shape)
                for _ = 1:3
                    step!(st)
                end
                saved = metal_hybrid_host_snapshot(st)
                @test saved.schema == (shape isa CIC ? 3 : 4)
                @test saved.configuration.eta === Float32(1e-2)
                @test saved.configuration.etaH === Float32(1e-4)
                mktempdir() do dir
                    raw = joinpath(dir, "resistive.chk")
                    archive = joinpath(dir, "resistive.run")
                    save_checkpoint(raw, st)
                    archive_run(archive, st; rng_seed = 0)
                    for _ = 1:2
                        step!(st)
                    end
                    reference = metal_hybrid_host_snapshot(st)
                    for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
                        other = make(resistive_model(), shape)
                        @test restore!(other, path) === other
                        restored = metal_hybrid_host_snapshot(other)
                        @test isequal(state_record(restored), state_record(saved))
                        for _ = 1:2
                            step!(other)
                        end
                        continued = metal_hybrid_host_snapshot(other)
                        @test continued.time === reference.time
                        @test continued.step == reference.step
                        # Atomic deposition order may differ at rounding level.
                        for c = 1:3
                            @test isapprox(
                                continued.fields.B[c],
                                reference.fields.B[c];
                                rtol = 1e-5,
                            )
                        end
                    end
                    # An ideal state rejects the resistive record unchanged.
                    ideal = make(ideal_model(), shape)
                    before = state_record(metal_hybrid_host_snapshot(ideal))
                    @test_throws ArgumentError load_checkpoint!(ideal, raw)
                    @test isequal(state_record(metal_hybrid_host_snapshot(ideal)), before)
                end
            end

            @testset "Metal hybrid legacy schema restores into an ideal state ($label)" begin
                legacy_schema, current_schema = shape isa CIC ? (1, 3) : (2, 4)
                source = make(ideal_model(), shape)
                for _ = 1:2
                    step!(source)
                end
                s = metal_hybrid_host_snapshot(source)
                @test s.schema == current_schema
                old = legacy_configuration(s.configuration)
                legacy = merge(s, (schema = legacy_schema, configuration = old))
                mktempdir() do dir
                    path = joinpath(dir, "legacy.chk")
                    Serialization.serialize(path, legacy)
                    target = make(ideal_model(), shape)
                    @test load_checkpoint!(target, path) === target
                    restored = metal_hybrid_host_snapshot(target)
                    @test restored.schema == current_schema
                    @test isequal(state_record(restored)[2:end], state_record(s)[2:end])
                    step!(target)
                    @test metal_hybrid_host_snapshot(target).step == s.step + 1

                    # A legacy record never restores into a resistive state,
                    # and the legacy schema refuses the current layout.
                    resistive = make(resistive_model(), shape)
                    before = state_record(metal_hybrid_host_snapshot(resistive))
                    @test_throws ArgumentError load_checkpoint!(resistive, path)
                    @test isequal(state_record(metal_hybrid_host_snapshot(resistive)), before)
                    mislabeled = joinpath(dir, "mislabeled.chk")
                    Serialization.serialize(mislabeled, merge(s, (schema = legacy_schema,)))
                    other = make(ideal_model(), shape)
                    @test_throws ArgumentError load_checkpoint!(other, mislabeled)
                end
            end
        end

        @testset "Metal hybrid rejects electron inertia" begin
            inertial = HybridModel(IsothermalElectrons(0.0f0); de2 = 1e-3, nfloor = 1e-8)
            @test_throws ArgumentError make(inertial, CIC())
        end
    end
end

end
