using Test
using HybridPlasmaPIC

# Detached exact views of checkpoint records, so isequal compares values only.
_harmonic_amr_value(x) = x
_harmonic_amr_value(x::Tuple) = map(_harmonic_amr_value, x)
_harmonic_amr_value(x::NamedTuple) = NamedTuple{keys(x)}(map(_harmonic_amr_value, values(x)))
_harmonic_amr_value(x::AbstractArray) = map(_harmonic_amr_value, x)
function _harmonic_amr_value(
    x::Union{
        AdaptiveCompositeESSolveReport,
        AdaptiveCompositeESStepReport,
        AdaptiveCompositeESRegridReport,
        HybridPlasmaPIC._AdaptiveCompositeCrossing,
        HybridPlasmaPIC._PeriodicCompositeTransport,
    },
)
    return NamedTuple{fieldnames(typeof(x))}(
        ntuple(i -> _harmonic_amr_value(getfield(x, i)), fieldcount(typeof(x))),
    )
end
_harmonic_amr_snapshot(st, species) =
    _harmonic_amr_value(HybridPlasmaPIC._checkpoint_state(st, species))

# A neutral unit-mass pair; the test chooses dyadic data and short steps.
function _harmonic_amr_pair(::Type{T}; shift = zero(T)) where {T}
    a = ParticleSet{2,T}(1; q = T(1), m = T(1))
    b = ParticleSet{2,T}(1; q = T(-1), m = T(1))
    a.x[1][1], a.x[2][1] = T(1) + shift, T(1.5)
    b.x[1][1], b.x[2][1] = T(2.75), T(2.5) - shift
    a.v[1][1], a.v[2][1], a.v[3][1] = T(0.25), T(0.125), T(0.0625)
    b.v[1][1], b.v[2][1], b.v[3][1] = T(-0.125), T(0.0625), zero(T)
    return [a, b]
end

# Independent exact kinetic energy sum m w |v|^2 / 2 over all three components.
function _harmonic_amr_kinetic(species)
    Q = Rational{BigInt}
    total = zero(Q)
    for ps in species, p in eachindex(ps.weight)
        total += Q(ps.m) * Q(ps.weight[p]) * sum(c -> Q(ps.v[c][p])^2, 1:3) / 2
    end
    return total
end

# Unwrapped displacement from two wrapped positions; valid while |dx| < L/2.
function _harmonic_amr_unwrap(before, after, L)
    delta = after - before
    delta > L / 2 && return delta - L
    delta < -L / 2 && return delta + L
    return delta
end

@testset "Prescribed harmonic field on the adaptive composite torus" begin
    H, Q = HybridPlasmaPIC, Rational{BigInt}

    @testset "Exact uniform-force kinematics $T" for T in (Float32, Float64)
        # Zero-weight tracers leave the source and phi exactly zero, so KDK
        # with constant acceleration a = qE/m is exact on dyadic data.
        mesh = CartesianAMRHierarchy((2, 2), (T(4), T(4)); periodic = true)
        tracers = ParticleSet{2,T}(3; q = T(1), m = T(2))
        x0 = ((T(0.5), T(3.75), T(2)), (T(0.75), T(1.25), T(3.5)))
        v0 = (
            (T(3), T(-5), T(0.25)),
            (T(0.25), T(-0.5), zero(T)),
            (T(0.125), zero(T), T(-0.375)),
        )
        for p = 1:3
            tracers.x[1][p], tracers.x[2][p] = x0[1][p], x0[2][p]
            for c = 1:3
                tracers.v[c][p] = v0[c][p]
            end
        end
        fill!(tracers.weight, zero(T))
        species = [tracers]
        clouds = (YeeTriangularCloud(T(0.375)), YeeTriangularCloud(T(0.5)))
        field = (T(0.5), zero(T))
        st = AdaptiveCompositeElectrostaticPIC(mesh, species; clouds, harmonic_field = field)
        @test st.harmonic_field === field
        @test st._configuration.harmonic_field === :prescribed_uniform_periodic_path_work_v1
        init!(st, species)
        @test all(iszero, st.phi)
        @test composite_electric_field(st, (T(1), T(3))) == (Q(1 // 2), zero(Q), zero(Q))
        means = patch_electric_field(st, 1)
        @test all(==(T(0.5)), means[1]) && all(iszero, means[2]) && all(iszero, means[3])
        d = composite_electrostatic_diagnostics(st, species)
        @test d.harmonic.field_energy == Q(1 // 2)^2 * 16 / 2
        @test iszero(d.harmonic.cross_energy) && iszero(d.harmonic.cumulative_work)
        L, dt = Q(4), Q(1 // 8)
        acceleration = (Q(1) * Q(1 // 2) / Q(2), zero(Q))
        winding = zeros(BigInt, 2, 3)
        steps = 16
        for k = 1:steps
            step!(st, species, T(dt))
            d = composite_electrostatic_diagnostics(st, species)
            t = k * dt
            for p = 1:3
                for axis = 1:2
                    winding[axis, p] += d.transport.winding[1][axis][p]
                    lifted = Q(x0[axis][p]) + Q(v0[axis][p]) * t + acceleration[axis] * t^2 / 2
                    @test Q(tracers.x[axis][p]) == mod(lifted, L)
                    @test Q(tracers.v[axis][p]) == Q(v0[axis][p]) + acceleration[axis] * t
                    @test iszero(d.transport.defect[1][axis][p])
                end
                @test tracers.v[3][p] == v0[3][p]
            end
            @test all(iszero, st.phi)
            @test iszero(d.harmonic.last_work) && iszero(d.accounting_defect)
        end
        t = steps * dt
        for p = 1:3, axis = 1:2
            lifted = Q(x0[axis][p]) + Q(v0[axis][p]) * t + acceleration[axis] * t^2 / 2
            @test winding[axis, p] == floor(BigInt, lifted / L)
        end
        @test winding[1, :] == BigInt[1, -2, 0] && all(iszero, winding[2, :])
    end

    @testset "Harmonic work ledger, regrid and persistence $T" for T in (Float32, Float64)
        base = CartesianAMRHierarchy((2, 2), (T(4), T(4)); periodic = true)
        fine = CartesianAMRHierarchy(base.nbase, base.L, ((0, (1, 1)),); periodic = true)
        clouds = (YeeTriangularCloud(T(0.625)), YeeTriangularCloud(T(0.5)))
        field = (T(0.25), zero(T))
        E = map(Q, field)
        L = Q(4)
        rtol = T(64) * eps(T)
        h = T(1 / 8)
        species = _harmonic_amr_pair(T)
        st = AdaptiveCompositeElectrostaticPIC(base, species; clouds, rtol, harmonic_field = field)
        init!(st, species)
        d = composite_electrostatic_diagnostics(st, species)
        @test iszero(d.harmonic.cumulative_work) && iszero(d.harmonic.last_work)
        @test d.harmonic.field_energy == (E[1]^2 + E[2]^2) * L^2 / 2
        @test iszero(d.accounting_defect)
        cumulative = zero(Q)
        empty_epoch = nothing
        empty_work = nothing
        for k = 1:6
            before = [map(x -> Q(x[1]), ps.x) for ps in species]
            U0 = composite_electrostatic_diagnostics(st, species).field_energy
            K0 = _harmonic_amr_kinetic(species)
            step!(st, species, h)
            increment = zero(Q)
            for (s, ps) in enumerate(species), axis = 1:2
                delta = _harmonic_amr_unwrap(before[s][axis], Q(ps.x[axis][1]), L)
                @test abs(delta) < L / 4
                increment += Q(ps.q) * Q(ps.weight[1]) * E[axis] * delta
            end
            @test !iszero(increment)
            cumulative += increment
            d = composite_electrostatic_diagnostics(st, species)
            report = d.last_step_report
            K1 = _harmonic_amr_kinetic(species)
            @test report.total_defect == (d.field_energy - U0) + (K1 - K0) - increment
            @test report.trajectory_defect == report.kick_work - report.source_work - increment
            @test d.harmonic.last_work == increment
            @test d.harmonic.cumulative_work == cumulative
            @test iszero(d.harmonic.cross_energy)
            @test iszero(d.accounting_defect)
            if k == 2
                regrid!(st, species, fine)
                d = composite_electrostatic_diagnostics(st, species)
                @test d.last_step_report === nothing
                @test d.harmonic.last_work == increment
                @test d.harmonic.cumulative_work == cumulative
                @test iszero(d.accounting_defect)
                empty_epoch = H._checkpoint_state(st, species)
                empty_work = (increment, cumulative)
            elseif k == 4
                adapt!(
                    st,
                    species;
                    refine_threshold = floatmax(T),
                    coarsen_threshold = floatmax(T) / 2,
                    max_level = 2,
                    buffer = 0,
                )
                @test isempty(st.mesh.refinements)
                d = composite_electrostatic_diagnostics(st, species)
                @test d.harmonic.cumulative_work == cumulative
                @test iszero(d.accounting_defect)
            end
        end

        saved = H._checkpoint_state(st, species)
        @test saved.integrator === :harmonic_adaptive_composite_es
        @test saved.schema_version === 20
        @test saved.harmonic_work == cumulative
        expected = _harmonic_amr_value(saved)

        # A retained empty epoch restores and re-derives its last path work.
        other = _harmonic_amr_pair(T; shift = T(0.25))
        destination = AdaptiveCompositeElectrostaticPIC(
            fine,
            other;
            clouds,
            rtol,
            harmonic_field = field,
        )
        init!(destination, other)
        H._restore_checkpoint_state!(destination, other, empty_epoch)
        @test isequal(
            _harmonic_amr_snapshot(destination, other),
            _harmonic_amr_value(empty_epoch),
        )
        restored = composite_electrostatic_diagnostics(destination, other)
        @test restored.harmonic.last_work == empty_work[1]
        @test restored.harmonic.cumulative_work == empty_work[2]
        @test iszero(restored.accounting_defect)

        mktempdir() do directory
            rawpath = joinpath(directory, "harmonic.chk")
            archivepath = joinpath(directory, "harmonic.run")
            save_checkpoint(rawpath, st, species)
            archive_run(archivepath, st, species; rng_seed = 0)
            load_checkpoint!(destination, other, rawpath)
            @test isequal(_harmonic_amr_snapshot(destination, other), expected)
            for _ = 1:2
                step!(st, species, h)
                step!(destination, other, h)
            end
            @test isequal(destination.phi, st.phi)
            for (left, right) in zip(other, species)
                @test isequal(left.x, right.x) && isequal(left.v, right.v)
            end
            @test isequal(
                _harmonic_amr_snapshot(destination, other),
                _harmonic_amr_snapshot(st, species),
            )
            load_archive!(destination, other, archivepath)
            @test isequal(_harmonic_amr_snapshot(destination, other), expected)
            @test destination.harmonic_field === field

            # A different or absent harmonic field rejects without mutation.
            for wrong in ((T(0.125), zero(T)), nothing)
                pair = _harmonic_amr_pair(T)
                target = AdaptiveCompositeElectrostaticPIC(
                    base,
                    pair;
                    clouds,
                    rtol,
                    harmonic_field = wrong,
                )
                init!(target, pair)
                unchanged = _harmonic_amr_snapshot(target, pair)
                @test_throws ArgumentError load_checkpoint!(target, pair, rawpath)
                @test_throws ArgumentError load_archive!(target, pair, archivepath)
                @test isequal(_harmonic_amr_snapshot(target, pair), unchanged)
            end

            # The ordinary torus keeps schema 1 and loads into its own target.
            plain_pair = _harmonic_amr_pair(T)
            plain = AdaptiveCompositeElectrostaticPIC(base, plain_pair; clouds, rtol)
            init!(plain, plain_pair)
            step!(plain, plain_pair, h)
            legacy = _harmonic_amr_snapshot(plain, plain_pair)
            @test legacy.integrator === :periodic_adaptive_composite_es
            @test legacy.schema_version === 1
            @test !haskey(legacy, :harmonic_work)
            @test legacy.configuration.harmonic_field === :zero_periodic_gradient_v1
            legacypath = joinpath(directory, "legacy.chk")
            save_checkpoint(legacypath, plain, plain_pair)
            plain_other = _harmonic_amr_pair(T; shift = T(0.5))
            plain_target = AdaptiveCompositeElectrostaticPIC(base, plain_other; clouds, rtol)
            init!(plain_target, plain_other)
            load_checkpoint!(plain_target, plain_other, legacypath)
            @test isequal(_harmonic_amr_snapshot(plain_target, plain_other), legacy)
            @test_throws ArgumentError load_checkpoint!(destination, other, legacypath)
            @test isequal(_harmonic_amr_snapshot(destination, other), expected)
        end

        # An all-zero field selects the ordinary model and checkpoint.
        zero_pair = _harmonic_amr_pair(T)
        zeroed = AdaptiveCompositeElectrostaticPIC(
            base,
            zero_pair;
            clouds,
            rtol,
            harmonic_field = (zero(T), -zero(T)),
        )
        ordinary = AdaptiveCompositeElectrostaticPIC(base, zero_pair; clouds, rtol)
        @test zeroed.harmonic_field === (zero(T), zero(T))
        @test isequal(zeroed._configuration, ordinary._configuration)
        init!(zeroed, zero_pair)
        @test H._checkpoint_state(zeroed, zero_pair).integrator === :periodic_adaptive_composite_es
        @test !haskey(composite_electrostatic_diagnostics(zeroed, zero_pair), :harmonic)
    end

    @testset "Mixed periodic/Neumann box and admission $T" for T in (Float32, Float64)
        clouds = (YeeTriangularCloud(T(0.625)), YeeTriangularCloud(T(0.5)))
        rtol = T(64) * eps(T)
        h = T(1 / 8)
        L = Q(4)
        mixed = CartesianAMRHierarchy(
            (2, 2),
            (T(4), T(4));
            periodic = (true, false),
            neumann = (false, true),
        )
        species = _harmonic_amr_pair(T)
        @test_throws ArgumentError AdaptiveCompositeElectrostaticPIC(
            mixed,
            species;
            clouds,
            harmonic_field = (zero(T), T(0.5)),
        )
        st = AdaptiveCompositeElectrostaticPIC(
            mixed,
            species;
            clouds,
            rtol,
            harmonic_field = (T(0.5), zero(T)),
        )
        init!(st, species)
        before = [Q(ps.x[1][1]) for ps in species]
        step!(st, species, h)
        work = zero(Q)
        for (s, ps) in enumerate(species)
            delta = _harmonic_amr_unwrap(before[s], Q(ps.x[1][1]), L)
            work += Q(ps.q) * Q(ps.weight[1]) * Q(1 // 2) * delta
        end
        @test !iszero(work)
        d = composite_electrostatic_diagnostics(st, species)
        @test d.harmonic.cumulative_work == d.harmonic.last_work == work
        @test iszero(d.accounting_defect)
        # A first-step empty epoch re-derives the first work from its payload.
        refined = CartesianAMRHierarchy(
            mixed.nbase,
            mixed.L,
            ((0, (1, 1)),);
            periodic = mixed.periodic_axes,
            neumann = mixed.neumann_axes,
        )
        regrid!(st, species, refined)
        d = composite_electrostatic_diagnostics(st, species)
        @test d.last_step_report === nothing && st.step == st.epoch_start_step == 1
        @test d.harmonic.cumulative_work == d.harmonic.last_work == work
        @test iszero(d.accounting_defect)
        snapshot = _harmonic_amr_snapshot(st, species)
        @test snapshot.integrator === :harmonic_adaptive_composite_es
        @test snapshot.schema_version === 20
        # Admitted boundary and material setters reject before any candidate.
        @test_throws ArgumentError set_neumann_flux!(st, species, ((0, 0), (1, -1)))
        @test_throws ArgumentError set_dielectric_permittivity!(st, species, 2)
        @test_throws ArgumentError set_electrostatic_boundary_profiles!(
            st,
            species,
            nothing,
            nothing;
            permittivity = 2,
        )
        @test isequal(_harmonic_amr_snapshot(st, species), snapshot)

        # A conductor cannot sustain a tangential uniform field.
        grounded = CartesianAMRHierarchy((2, 2), (T(4), T(4)); periodic = (true, false))
        ordinary = AdaptiveCompositeElectrostaticPIC(grounded, species; clouds)
        @test ordinary.harmonic_field === (zero(T), zero(T))
        @test_throws ArgumentError AdaptiveCompositeElectrostaticPIC(
            grounded,
            species;
            clouds,
            harmonic_field = (T(0.5), zero(T)),
        )
        torus = CartesianAMRHierarchy((2, 2), (T(4), T(4)); periodic = true)
        @test_throws ArgumentError AdaptiveCompositeElectrostaticPIC(
            torus,
            species;
            clouds,
            permittivity = 2,
            harmonic_field = (T(0.5), zero(T)),
        )
        tiny = T === Float32 ? 1e-50 : big"1e-400"
        @test iszero(T(tiny))
        @test_throws ArgumentError AdaptiveCompositeElectrostaticPIC(
            torus,
            species;
            clouds,
            harmonic_field = (tiny, zero(T)),
        )
        @test_throws ArgumentError AdaptiveCompositeElectrostaticPIC(
            torus,
            species;
            clouds,
            harmonic_field = (T(0.5),),
        )
        @test_throws ArgumentError AdaptiveCompositeElectrostaticPIC(
            torus,
            species;
            clouds,
            harmonic_field = [T(0.5), zero(T)],
        )
        @test_throws ArgumentError AdaptiveCompositeElectrostaticPIC(
            torus,
            species;
            clouds,
            harmonic_field = (T(Inf), zero(T)),
        )
        active = AdaptiveCompositeElectrostaticPIC(
            torus,
            species;
            clouds,
            rtol,
            harmonic_field = (T(0.5), T(-0.25)),
        )
        init!(active, species)
        unchanged = _harmonic_amr_snapshot(active, species)
        @test_throws ArgumentError set_dielectric_permittivity!(active, species, 2)
        @test isequal(_harmonic_amr_snapshot(active, species), unchanged)
    end
end
