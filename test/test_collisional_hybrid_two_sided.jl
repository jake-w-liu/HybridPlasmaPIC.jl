using Test, Random, Serialization
using HybridPlasmaPIC
isdefined(@__MODULE__, :_composition_fixture) || include("collisional_fixtures.jl")

# Bind a fixture's unadvanced inner stepper to a variable-interval wrapper with
# the requested split. The fixture's own wrapper is discarded without use.
function _two_sided_wrapper(st, species; split = :coulomb_field_coulomb, seed = 712)
    R = typeof(st.rng)
    return CollisionalHybridStepper(
        st.inner,
        species;
        dt = st.dt,
        rng = R(seed),
        coulomb_log = st.coulomb_log,
        epsilon0 = st.epsilon0,
        weight_to_number = st.weight_to_number,
        u_floor = st.u_floor,
        variable_intervals = true,
        split,
    )
end

function _two_sided_fixture(
    ::Val{D},
    ::Type{T},
    R;
    split = :coulomb_field_coulomb,
    kwargs...,
) where {D,T}
    base, species = _composition_fixture(Val(D), T, R; kwargs...)
    return _two_sided_wrapper(base, species; split), species
end

# Complete accepted state: the composed snapshot plus receipts and intervals.
function _two_sided_state(st, species)
    history = st.intervals
    return deepcopy((
        snapshot = _composition_snapshot(st, species),
        work = (st.last_initial_work, st.last_endpoint_work, st.cumulative_work),
        runs = history.runs,
        elapsed = history.elapsed,
        last = history.last,
    ))
end

_two_sided_particles(species) = [HybridPlasmaPIC._checkpoint_particle_state(p) for p in species]

# The canonical rejected-pressure fixture: the second of two magnetic
# subcycles rejects a negative pressure stage for dt = 0.8.
function _two_sided_pressure_fixture()
    grid = FourierGrid((32,), (2pi,))
    ions = ParticleSet{1,Float64}(128)
    load_lattice_1d!(ions, 0.0, grid.L[1])
    set_density_weight!(ions, 1.0, grid)
    @. ions.v[1] = sin(ions.x[1])
    stepper = HybridStepper(grid, HybridModel(EvolvingElectrons(3.0)), CIC(), nparticles(ions))
    fill!(stepper.fields.pe, 1.0)
    wrapper = CollisionalHybridStepper(
        stepper,
        [ions];
        dt = 0.8,
        rng = Xoshiro(712),
        coulomb_log = 0.05,
        epsilon0 = 1.0,
        weight_to_number = 1.0,
        variable_intervals = true,
        split = :coulomb_field_coulomb,
    )
    init!(wrapper, wrapper.species)
    return wrapper, wrapper.species
end

function _two_sided_transport_fixture(::Type{T}) where {T}
    base, species = _composition_transport_fixture(T, Xoshiro)
    return _two_sided_wrapper(base, species), species
end

function _two_sided_kinetic(species)
    total = 0.0
    for p in species, j in eachindex(p.weight)
        speed2 = sum(Float64(p.v[c][j])^2 for c = 1:3)
        total += Float64(p.m) / 2 * Float64(p.weight[j]) * speed2
    end
    return total
end

@testset "Collisional hybrid two-sided synchronized split" begin
    H = HybridPlasmaPIC

    @testset "admission and diagnostics ownership" begin
        base, ps = _composition_fixture(Val(1), Float64, Xoshiro)
        make(; kwargs...) = CollisionalHybridStepper(
            base.inner,
            ps;
            dt = base.dt,
            rng = Xoshiro(1),
            coulomb_log = 0.05,
            epsilon0 = 1.0,
            weight_to_number = 1.0,
            kwargs...,
        )
        @test_throws ArgumentError make(; variable_intervals = true, split = :symmetric)
        @test_throws ArgumentError make(; split = :coulomb_field_coulomb)
        request = ElectronIonThermalExchange(; electron_mass = 1 / 1836, coulomb_log = 1.0)
        failure = try
            make(;
                variable_intervals = true,
                split = :coulomb_field_coulomb,
                electron_ion = request,
            )
            nothing
        catch error
            error
        end
        @test failure isa ArgumentError
        @test occursin("electron-ion", sprint(showerror, failure))
        lie = make(; variable_intervals = true)
        @test lie.split === :field_then_coulomb
        @test lie.phase_work === nothing
        init!(lie, ps)
        @test_throws ArgumentError H.collisional_hybrid_collision_work(lie, ps)
        @test !lie.busy[]
        st = make(; variable_intervals = true, split = :coulomb_field_coulomb)
        @test all(length(a) == sum(nparticles, ps) for a in st.phase_work)
        init!(st, ps)
        work = H.collisional_hybrid_collision_work(st, ps)
        @test work.split_policy === :coulomb_field_coulomb
        @test all(iszero, values(work)[2:end])
        entry = _two_sided_state(st, ps)
        @test step!(st, ps, 0.0) === st
        @test isequal(entry, _two_sided_state(st, ps))
        # The phase scratch must stay independent of the inner particle workspaces.
        saved = st.phase_work[1]
        st.inner.Ep = (st.phase_work[1], st.inner.Ep[2], st.inner.Ep[3])
        @test_throws ArgumentError step!(st, ps, st.dt)
        @test isequal(entry, _two_sided_state(st, ps))
        @test st.phase_work[1] === saved
        @test !st.busy[]
    end

    @testset "exact frozen-identity sequence T=$T RNG=$R" for T in (Float32, Float64),
        R in (Xoshiro, MersenneTwister)

        # B=0 and cold isothermal electrons make E exactly zero, so every Boris
        # phase map is the identity. The independent reference is the public
        # half collision, the plain stepper and the second half collision, then
        # the canonical moment/Ohm/carried-E formation from the result.
        quiet = (magnetic = zero(T), temperature = zero(T))
        st, ps = _two_sided_fixture(Val(1), T, R; quiet...)
        lie, lps = _two_sided_fixture(Val(1), T, R; split = :field_then_coulomb, quiet...)
        reference, rps = _composition_fixture(Val(1), T, R; quiet...)
        init!(st, ps)
        init!(lie, lps)
        init!(reference, rps)
        collide(h) = collide_coulomb!(
            rps,
            reference.grid,
            h;
            coulomb_log = reference.coulomb_log,
            epsilon0 = reference.epsilon0,
            weight_to_number = reference.weight_to_number,
            u_floor = reference.u_floor,
            rng = reference.rng,
            workspace = reference.workspace,
        )
        for h in T.((0.01, 0.02, 0.005))
            @test step!(st, ps, h) === st
            step!(lie, lps, h)
            collide(h / 2)
            step!(reference.inner, rps, h)
            collide(h / 2)
            H._hybrid_integer_moments!(reference.inner, rps)
            H._carried_ohms_law!(reference.inner)
            H._recenter_carried_E!(reference.inner, rps, h)
            @test all(c -> all(iszero, st.inner.fields.E[c]), 1:3)
            @test isequal(_composition_physical(st, ps), _composition_physical(reference, rps))
            # A full-h endpoint collision, a wrong RNG order or a missing opening
            # half all reproduce the Lie history instead.
            @test !isequal(_two_sided_particles(ps), _two_sided_particles(lps))
        end
        phase = H.collisional_hybrid_phase(st, ps)
        @test isequal(phase, H.collisional_hybrid_phase(lie, lps))
        @test phase.step == 3
    end

    @testset "zero logarithms reproduce a bare HybridStepper D=$D T=$T" for D = 1:3,
        T in (Float32, Float64)

        for logs in (zero(T), zeros(T, 2, 2))
            st, ps = _two_sided_fixture(Val(D), T, Xoshiro; logs)
            _, plain_ps = _composition_fixture(Val(D), T, Xoshiro; logs)
            g = FourierGrid(st.grid.n, st.grid.L)
            plain = HybridStepper(g, st.inner.model, st.inner.shape, sum(nparticles, plain_ps))
            foreach(copyto!, plain.fields.B, st.inner.fields.B)
            init!(st, ps)
            init!(plain, plain_ps)
            rng = _composition_rng_state(st.rng)
            for h in T.((0.01, 0.02, 0.005))
                @test step!(st, ps, h) === st
                step!(plain, plain_ps, h)
                @test isequal(_two_sided_particles(ps), _two_sided_particles(plain_ps))
                @test isequal(
                    H._hybrid_field_state(st.inner.fields),
                    H._hybrid_field_state(plain.fields),
                )
                @test st.inner.fields.floor_count[] == plain.fields.floor_count[]
                @test (st.inner.time[], st.inner.step[], st.inner.last_dt[]) ===
                      (plain.time[], plain.step[], plain.last_dt[])
            end
            @test isequal(_composition_rng_state(st.rng), rng)
            work = H.collisional_hybrid_collision_work(st, ps)
            @test all(iszero, values(work)[2:end])
        end
    end

    @testset "one marker per cell keeps carried bits D=$D T=$T RNG=$R" for D = 1:3,
        T in (Float32, Float64),
        R in (Xoshiro, MersenneTwister)

        # With an active logarithm and B != 0 there are no pairs, so the phase
        # maps must leave the carried bits exactly and add no field change.
        st, ps = _two_sided_fixture(Val(D), T, R; ns = 1, count = 4^D)
        _, plain_ps = _composition_fixture(Val(D), T, R; ns = 1, count = 4^D)
        cells = [ntuple(d -> floor(Int, ps[1].x[d][j] / st.grid.dx[d]), D) for j = 1:4^D]
        @test nparticles(ps[1]) == 4^D
        @test allunique(cells)
        g = FourierGrid(st.grid.n, st.grid.L)
        plain = HybridStepper(g, st.inner.model, st.inner.shape, nparticles(plain_ps[1]))
        foreach(copyto!, plain.fields.B, st.inner.fields.B)
        @test any(!iszero, st.inner.fields.B[1])
        init!(st, ps)
        init!(plain, plain_ps)
        rng = _composition_rng_state(st.rng)
        for h in T.((0.01, 0.02, 0.005))
            @test step!(st, ps, h) === st
            step!(plain, plain_ps, h)
            @test isequal(_two_sided_particles(ps), _two_sided_particles(plain_ps))
            @test isequal(
                H._hybrid_field_state(st.inner.fields),
                H._hybrid_field_state(plain.fields),
            )
            @test st.inner.fields.floor_count[] == plain.fields.floor_count[]
        end
        @test isequal(_composition_rng_state(st.rng), rng)
        work = H.collisional_hybrid_collision_work(st, ps)
        @test all(iszero, values(work)[2:end])
    end

    @testset "equal-weight receipts T=$T RNG=$R" for T in (Float32, Float64),
        R in (Xoshiro, MersenneTwister)

        st, ps = _two_sided_fixture(Val(1), T, R)
        @test allequal(w for p in ps for w in p.weight)
        init!(st, ps)
        total = (zero(Rational{BigInt}), zero(Rational{BigInt}))
        for (k, h) in enumerate(T.((0.01, 0.02, 0.005)))
            step!(st, ps, h)
            w = H.collisional_hybrid_collision_work(st, ps)
            # Equal macro-weights conserve pair energy to roundoff in the
            # scattered (synchronous) frame.
            bound = 128 * eps(T) * _two_sided_kinetic(ps)
            @test abs(Float64(w.last_initial_synchronous)) <= bound
            @test abs(Float64(w.last_endpoint_synchronous)) <= bound
            # The frozen-field maps do work, so the carried receipts differ,
            # except for the first opening half on physical velocities.
            @test !isequal(w.last_endpoint_synchronous, w.last_endpoint_carried)
            if k == 1
                @test isequal(w.last_initial_synchronous, w.last_initial_carried)
            else
                @test !isequal(w.last_initial_synchronous, w.last_initial_carried)
            end
            total = (
                total[1] + w.last_initial_synchronous + w.last_endpoint_synchronous,
                total[2] + w.last_initial_carried + w.last_endpoint_carried,
            )
            @test isequal((w.cumulative_synchronous, w.cumulative_carried), total)
            @test w.last_endpoint_synchronous isa Rational{BigInt}
        end
    end

    @testset "rejected pressure stage restores the two-sided state" begin
        # The opening half has already scattered and refreshed E^0 when the
        # second magnetic subcycle rejects the canonical pressure stage.
        st, ps = _two_sided_pressure_fixture()
        entry = _two_sided_state(st, ps)
        pressure_identity = st.inner.fields.pe
        failure = try
            step!(st, ps, 0.8; NB = 2)
            nothing
        catch error
            error
        end
        @test failure isa ArgumentError
        @test isequal(entry, _two_sided_state(st, ps))
        @test st.inner.fields.pe === pressure_identity
        @test st.pending_endpoint_work === nothing
        @test !st.busy[]
        fresh, fps = _two_sided_pressure_fixture()
        for h in (0.05, 0.02)
            @test step!(st, ps, h; NB = 2) === st
            @test step!(fresh, fps, h; NB = 2) === fresh
            @test isequal(_two_sided_state(st, ps), _two_sided_state(fresh, fps))
        end
    end

    @testset "transport force composition and in-memory restore $T" for T in (Float32, Float64)
        st, ps = _two_sided_transport_fixture(T)
        init!(st, ps)
        for h in T.((0.001, 0.002))
            @test step!(st, ps, h) === st
        end
        @test all(c -> all(isfinite, st.inner.pressure_work.Eforce[c]), 1:3)
        saved = deepcopy(H._checkpoint_state(st, ps))
        @test saved.schema === 6
        dest, dps = _two_sided_transport_fixture(T)
        init!(dest, dps)
        @test H._restore_checkpoint_state!(dest, dps, saved) === dest
        @test isequal(_two_sided_state(dest, dps), _two_sided_state(st, ps))
        step!(st, ps, T(0.001))
        step!(dest, dps, T(0.001))
        @test isequal(_two_sided_state(dest, dps), _two_sided_state(st, ps))
    end

    @testset "malformed schema-6 receipts reject before publication" begin
        st, ps = _two_sided_fixture(Val(1), Float64, Xoshiro)
        init!(st, ps)
        dest, dps = _two_sided_fixture(Val(1), Float64, Xoshiro)
        init!(dest, dps)
        unadvanced = deepcopy(H._checkpoint_state(dest, dps))
        @test unadvanced.schema === 6
        @test all(iszero, unadvanced.cumulative_work)
        step!(st, ps, 0.01)
        saved = deepcopy(H._checkpoint_state(st, ps))
        @test saved.schema === 6
        @test saved.split_policy === :coulomb_field_coulomb
        @test saved.source_interval_policy === :field_interval_two_sided_synchronized_v1
        @test keys(saved)[(end-3):end] ==
              (:split_policy, :last_initial_work, :last_endpoint_work, :cumulative_work)
        @test isequal(saved.last_initial_work[1], saved.last_initial_work[2])
        @test !all(iszero, saved.cumulative_work)
        entry = _two_sided_state(dest, dps)
        initial, endpoint, cumulative =
            saved.last_initial_work, saved.last_endpoint_work, saved.cumulative_work
        corruptions = Any[
            merge(saved, (cumulative_work = (cumulative[1] + 1, cumulative[2]),)),
            merge(saved, (last_initial_work = (initial[1] + 1, initial[2] + 1),)),
            merge(saved, (last_initial_work = (initial[1], initial[2] + 1),)),
            merge(saved, (last_endpoint_work = (1 // 1, 0 // 1),)),
            merge(saved, (last_endpoint_work = (big(1) // big(0), endpoint[2]),)),
            merge(saved, (split_policy = :field_then_coulomb,)),
            merge(saved, (schema = 5,)),
            merge(saved, (source_interval_policy = :field_interval_post_field_midpoint_lie_v1,)),
            NamedTuple{Tuple(k for k in keys(saved) if k !== :cumulative_work)}(saved),
            merge(unadvanced, (last_endpoint_work = (big(1) // big(1), big(0) // big(1)),)),
        ]
        for corrupt in corruptions
            @test_throws ArgumentError H._restore_checkpoint_state!(dest, dps, corrupt)
            @test isequal(entry, _two_sided_state(dest, dps))
            @test !dest.busy[]
        end
        @test H._restore_checkpoint_state!(dest, dps, saved) === dest
        @test isequal(_two_sided_state(dest, dps), _two_sided_state(st, ps))
        @test isequal(
            H.collisional_hybrid_collision_work(dest, dps),
            H.collisional_hybrid_collision_work(st, ps),
        )
    end

    @testset "restart continues the uninterrupted run R=$R" for R in (Xoshiro, MersenneTwister)
        logs = [0.05 0.02 0.01; 0.02 0.04 0.03; 0.01 0.03 0.06]
        make(split = :coulomb_field_coulomb) =
            _two_sided_fixture(Val(2), Float64, R; ns = 3, logs, split)
        steps = (0.01, 0.02, 0.005, 0.005, 0.02, 0.01)
        run, rps = make()
        init!(run, rps)
        mktempdir() do dir
            path = joinpath(dir, "two-sided-3.bin")
            archive = joinpath(dir, "two-sided-3-archive.bin")
            boundary = nothing
            for (k, h) in enumerate(steps)
                step!(run, rps, h)
                if k == 3
                    @test save_checkpoint(path, run, rps) == path
                    @test archive_run(archive, run, rps; rng_seed = 712) == archive
                    boundary = _two_sided_state(run, rps)
                end
            end
            @test load_archive(archive).state.schema === 6
            for load! in (load_checkpoint!, load_archive!)
                resumed, sps = make()
                @test load!(resumed, sps, load! === load_checkpoint! ? path : archive) === resumed
                @test isequal(_two_sided_state(resumed, sps), boundary)
                for h in steps[4:end]
                    step!(resumed, sps, h)
                end
                @test isequal(_two_sided_state(resumed, sps), _two_sided_state(run, rps))
                @test isequal(
                    H.collisional_hybrid_phase(resumed, sps),
                    H.collisional_hybrid_phase(run, rps),
                )
                @test isequal(
                    H.collisional_hybrid_collision_work(resumed, sps),
                    H.collisional_hybrid_collision_work(run, rps),
                )
            end
            # The seed alone is not a continuation state.
            seed_only, qps = make()
            load_checkpoint!(seed_only, qps, path)
            copy!(seed_only.rng, R(712))
            for h in steps[4:end]
                step!(seed_only, qps, h)
            end
            @test !isequal(_two_sided_particles(qps), _two_sided_particles(rps))

            # Exact field inventories reject cross-loading in both directions.
            lie, lps = make(:field_then_coulomb)
            init!(lie, lps)
            entry = _two_sided_state(lie, lps)
            @test_throws ArgumentError load_checkpoint!(lie, lps, path)
            @test isequal(entry, _two_sided_state(lie, lps))
            fixed, fps = _composition_fixture(Val(2), Float64, R; ns = 3, logs)
            init!(fixed, fps)
            fixed_entry = _composition_snapshot(fixed, fps)
            @test_throws ArgumentError load_checkpoint!(fixed, fps, path)
            @test isequal(fixed_entry, _composition_snapshot(fixed, fps))
            step!(lie, lps, steps[1])
            lie_path = joinpath(dir, "lie-1.bin")
            save_checkpoint(lie_path, lie, lps)
            @test H._checkpoint_state(lie, lps).schema === 5
            target, tps = make()
            init!(target, tps)
            target_entry = _two_sided_state(target, tps)
            @test_throws ArgumentError load_checkpoint!(target, tps, lie_path)
            @test isequal(target_entry, _two_sided_state(target, tps))
        end
    end
end
