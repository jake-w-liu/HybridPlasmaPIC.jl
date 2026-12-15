using Test
using HybridPlasmaPIC
using Serialization: serialize

function _implicit_yee_em_snapshot(state, species)
    saved = HybridPlasmaPIC._checkpoint_state(state, species)
    report = saved.last_report
    values =
        report === nothing ? nothing :
        NamedTuple{fieldnames(typeof(report))}(
            ntuple(i -> getfield(report, i), fieldcount(typeof(report))),
        )
    return merge(saved, (last_report = values,))
end

# Neutral two-species lattice: 4n co-located particles per species, electrons
# sinusoidally perturbed around the uniform ion lattice.
function _implicit_yee_plasma(::Type{T}, n, amp; ion_mass = T(100)) where {T}
    L, np = T(n), 4n
    xs = [(T(i) - T(1) / 2) * L / np for i = 1:np]
    electrons = ParticleSet{1,T}(np; q = -one(T), m = one(T))
    ions = ParticleSet{1,T}(np; q = one(T), m = ion_mass)
    electrons.x[1] .= mod.(xs .+ amp .* sin.(2 * T(pi) .* xs ./ L), L)
    ions.x[1] .= xs
    return [electrons, ions]
end

# The stepper is generic over its admitted Float32/Float64; Float64 is exercised.
@testset "Compatible periodic Yee implicit EM" begin
    Q = HybridPlasmaPIC._exact_rational
    T = Float64
    gate = Q(256eps(T))
    grid(n = 16) = YeeGrid((n,), (T(n),); boundaries = (:periodic,))
    shape1 = YeeTriangularCloud(one(T))
    stepper(species; kwargs...) =
        ImplicitYeeEMPICStepper(grid(), species; shape = shape1, c = T(10), kwargs...)
    @testset "analytic uniform DC step" begin
        np = 64
        xs = [(T(i) - T(1) / 2) / T(4) for i = 1:np]
        species = [
            ParticleSet{1,T}(np; q = -one(T), m = one(T)),
            ParticleSet{1,T}(np; q = one(T), m = one(T)),
        ]
        for ps in species
            ps.x[1] .= xs
        end
        st = stepper(species)
        st.fields.E[1] .= T(1 / 8)
        init!(st, species)
        step!(st, species, T(1 / 8))
        atol = 32 * (st.last_report.tolerance + eps(T))
        # omega^2 = 128/16 = 8, omega^2*dt^2/4 = 1/32: E1 = E0(1-1/32)/(1+1/32),
        # v1 = (q/m) dt E0/(1+1/32).
        @test isapprox(st.fields.E[1], fill(T(1 / 8) * T(31 / 33), 16); atol, rtol = zero(T))
        for ps in species
            @test isapprox(ps.v[1], fill(ps.q / 66, np); atol, rtol = zero(T))
        end
    end
    @testset "nonuniform published Ex, even and odd n" begin
        for n in (16, 15)
            species = _implicit_yee_plasma(T, n, T(0.3))
            st = ImplicitYeeEMPICStepper(grid(n), species; shape = shape1, c = T(10))
            init!(st, species)
            for _ = 1:2
                step!(st, species, T(0.5))
                r = st.last_report
                @test r.gauss <= gate
                @test r.continuity <= gate
                @test r.energy_change == sum(r.defects)
                @test iszero(r.defects[2])
                @test iszero(r.curl_adjoint_work)
                @test r.defects[1] == r.particle_residual_work
                @test r.defects[4] == r.field_residual_work + r.curl_adjoint_work
                E1 = st.fields.E[1]
                @test maximum(
                    i -> abs(Q(E1[i]) - Q(E1[i == 1 ? n : i - 1]) - st.charge_np1[i]),
                    1:n,
                ) / r.charge_scale <= gate
            end
        end
    end
    @testset "diagnostics and persistence" begin
        species = _implicit_yee_plasma(T, 16, T(0.3))
        st = stepper(species)
        init!(st, species)
        step!(st, species, T(0.1))
        diag = implicit_yee_em_diagnostics(st, species)
        @test diag.total isa T
        @test diag.gauss <= gate
        @test diag.current_time_offset == -T(0.1) / 2
        step!(st, species, T(0.1))
        mktempdir() do directory
            checkpoint = joinpath(directory, "pyee.chk")
            archive = joinpath(directory, "pyee.run")
            save_checkpoint(checkpoint, st, species)
            saved = _implicit_yee_em_snapshot(st, species)
            step!(st, species, T(0.1))
            load_checkpoint!(st, species, checkpoint)
            @test isequal(_implicit_yee_em_snapshot(st, species), saved)
            archive_run(archive, st, species; rng_seed = 0)
            step!(st, species, T(0.1))
            load_archive!(st, species, archive)
            @test isequal(_implicit_yee_em_snapshot(st, species), saved)

            # The original periodic solver admitted only sub-period paths.
            # Schema and path must migrate together, with all other policies fixed.
            modern = HybridPlasmaPIC._checkpoint_state(st, species)
            @test modern.schema === 2
            path = :straight_less_than_one_period_v1
            configuration = merge(modern.configuration, (; path))
            legacy = merge(modern, (; schema = 1, configuration))
            meta = HybridPlasmaPIC.capture_metadata(; rng_seed = 0)
            serialize(checkpoint, legacy)
            HybridPlasmaPIC.save_run(archive, legacy, meta)
            for (load!, file) in ((load_checkpoint!, checkpoint), (load_archive!, archive))
                step!(st, species, T(0.1))
                load!(st, species, file)
                @test isequal(_implicit_yee_em_snapshot(st, species), saved)
            end
            HybridPlasmaPIC.save_run(archive, merge(modern, (schema = 1,)), meta)
            @test_throws ArgumentError load_archive!(st, species, archive)
            @test isequal(_implicit_yee_em_snapshot(st, species), saved)
        end
    end
    @testset "failure preservation" begin
        species = _implicit_yee_plasma(T, 16, T(0.3))
        failed = stepper(species; max_newton = 0)
        init!(failed, species)
        before = _implicit_yee_em_snapshot(failed, species)
        @test_throws ImplicitEMConvergenceError step!(failed, species, T(0.1))
        @test isequal(_implicit_yee_em_snapshot(failed, species), before)
        @test step!(failed, species, zero(T)) === failed
        @test step!(failed, species, -zero(T)) === failed
        @test isequal(_implicit_yee_em_snapshot(failed, species), before)
        @test_throws ArgumentError step!(failed, species, -one(T))
        @test isequal(_implicit_yee_em_snapshot(failed, species), before)
    end
    @testset "constructor rejections" begin
        species = _implicit_yee_plasma(T, 16, zero(T))
        reject(g, s; shape = shape1) =
            @test_throws ArgumentError ImplicitYeeEMPICStepper(g, s; shape, c = T(10))
        # Non-periodic boundaries.
        reject(YeeGrid((16,), (T(16),)), species)
        # Period n*dx is 1-2^-54, so a = 1 exceeds it.
        reject(YeeGrid((3,), (one(T),); boundaries = (:periodic,)), species)
        # The support policy admits 0 < a <= n*dx = 16 on this grid.
        reject(grid(), species; shape = YeeTriangularCloud(nextfloat(T(16))))
        # A non-neutral single species.
        electrons = [ParticleSet{1,T}(4; q = -one(T), m = one(T))]
        electrons[1].x[1] .= T.(1:4)
        reject(grid(), electrons)
        # A marker on the upper periodic endpoint.
        boundary_species = _implicit_yee_plasma(T, 16, zero(T))
        boundary_species[1].x[1][1] = T(16)
        reject(grid(), boundary_species)
    end
end
