# Historical writers and the current reader run in separate Julia processes.
# checkpoint_writer.jl prepares each checkout before precompilation. Pass
# "checkpoint_migrations.jl baseline baseline2 baseline3 baseline4" with the four
# revisions below in order, or provide just one checkout for a focused run.
using HybridPlasmaPIC, Serialization, SHA, Test
include(joinpath(@__DIR__, "..", "test", "support", "TestSupport.jl"))
using .TestSupport
include("checkpoint_writer.jl")

const H = HybridPlasmaPIC
const WRITERS = (
    "71c071637c963ff17811a0ebecd8e2d68903715d" => (:generic, :planar),
    "18989472281905db75c89cff037a417301407d8a" => (:implicit,),
    "ecf85641a14505dfd5d62bac220a77533fa1d239" => (:open, :thermal),
    "3e8551862378827d545094281a8f4eaeaaa50d0d" => (:periodic, :vacuum, :hybrid, :chain),
)
const YEE_CASES = (:implicit, :periodic, :vacuum)
const HYBRID_CASES = (:hybrid, :chain)
const OPEN_STEP = 1 / 64
const SEED = 5
revision(root) = readchomp(`git -C $root rev-parse HEAD`)
digest(path) = bytes2hex(open(sha256, path))

# One marker of each species per cell, all of unit mass.
function uniform_pair(charges = (-1.0, 1.0))
    species = [ParticleSet{1,Float64}(4; q, m = 1.0) for q in charges]
    for (i, ps) in enumerate(species)
        ps.x[1] .= (0:3) .+ 1 / 2
        ps.weight .= 1
        ps.id .= 4(i - 1) .+ (1:4)
        ps.tag .= i
    end
    return species
end

function build(case; destination = false)
    if case in (:generic, :planar)
        species = uniform_pair()
        grid = FourierGrid((4,), (4.0,))
        model = case === :generic ? EMPIC : EMPIC1D
        # Restore must replace this slower destination kick and its history.
        options = destination ? (; n_sub = 3, species_stride = [3, 0]) : (; n_sub = 2)
        st = model(grid, species; mobile = [true, false], options...)
        init_empic!(st, species)
        fill!(case === :generic ? st.E[2] : st.Ey, 1 / 4)
        return st, species
    elseif case in YEE_CASES
        species = uniform_pair()
        grid = YeeGrid((4,), (4.0,); boundaries = (:periodic,))
        options = case === :vacuum ? (; preconditioner = :vacuum_maxwell) : (;)
        st = ImplicitYeeEMPICStepper(grid, species; shape = YeeTriangularCloud(1.0), options...)
        fill!(st.fields.E[2], 1 / 4)
        init!(st, species)
        return st, species
    elseif case in HYBRID_CASES
        species = uniform_pair((1.0, 1.0))
        for (ps, direction) in zip(species, (-1, 1))
            ps.weight .= 1 / 2
            ps.v[2] .= direction / 4
        end
        grid = FourierGrid((4,), (4.0,))
        model = HybridModel(IsothermalElectrons(1 / 2))
        options = case === :chain ? (; preconditioner = :boris_chain, subcycles = 2) : (;)
        st = ImplicitHybridStepper(grid, model, CIC(), species; options...)
        fill!(st.fields.B[1], 1.0)
        init!(st, species)
        return st, species
    end
    # The two species start at rest with cancelling charge between conducting plates.
    periodic = (false, true, true)
    mesh = CartesianAMRHierarchy((2, 2, 2), (2.0, 3.0, 1.0), (); periodic)
    species = [ParticleSet{3,Float64}(1; q, m = 1.0) for q in (-1.0, 1.0)]
    for (i, ps) in enumerate(species)
        ps.id[1] = i
        ps.weight[1] = 1
        foreach(x -> fill!(x, 1 / 2), ps.x)
    end
    # The face area is three. Unit flux supplies one thermal marker per step.
    source = (
        population = 2,
        axis = 1,
        side = :upper,
        flux = 1.0,
        weight = 3OPEN_STEP,
        temperature = (1 / 4, 1 / 2, 1.0),
        tag = 7,
    )
    thermal_inflow = case === :thermal ? (seed = SEED, sources = (source,)) : nothing
    options = (; particle_boundary = :open, thermal_inflow)
    return (AdaptiveYeeEMPIC(AdaptiveYeeCoupling(mesh), species; options...),)
end

function advance!(case, models, step)
    if case in (:generic, :planar)
        step_empic!(models..., step == 1 ? 1 / 4 : 1 / 8)
    elseif case in YEE_CASES || case in HYBRID_CASES
        step!(models..., 1 / 8)
    else
        launch = (population = 1, position = (0, 1, 1 / 4), velocity = (2, 0, 0), weight = 1 / 8)
        step!(only(models), OPEN_STEP; emissions = (launch,))
    end
end

function write_records(sha, cases)
    revision(pkgdir(H)) == sha || error("Wrong historical package loaded")
    krylov = isdefined(H, :Krylov) ? "Krylov $(Base.pkgversion(H.Krylov))" : "internal GMRES"
    println("Writer ", sha, " with ", krylov)
    for case in cases
        models = build(case)
        advance!(case, models, 1)
        raw, archive = "results/$case.chk", "results/$case.run"
        save_checkpoint(raw, models...)
        archive_run(archive, models...; rng_seed = SEED)
        println((; case, raw = digest(raw), archive = digest(archive)))
    end
end

# Only the listed tags and schedule entries may change in transit. Check
# every other saved value including reports, exact charges, IDs and receipts.
function expected_record(case, old)
    if case in YEE_CASES
        vacuum = case === :vacuum
        schema = vacuum ? 34 : 2
        path = :straight_periodic_full_cycles_v2
        @test old.schema === (case === :implicit ? 1 : schema)
        expected_path = case === :implicit ? :straight_less_than_one_period_v1 : path
        @test old.configuration.path === expected_path
        if vacuum
            @test old.configuration.solver ===
                  :newton_forward_jv_gmres_vacuum_maxwell_right_armijo_v1
            solver = :newton_forward_jv_gmres_vacuum_maxwell_right_armijo_v2
        else
            @test old.configuration.solver === :newton_forward_jv_gmres_identity_armijo_v1
            solver = :newton_forward_jv_gmres_identity_armijo_v2
        end
        return (; old..., schema, configuration = (; old.configuration..., path, solver))
    elseif case in HYBRID_CASES
        if case === :chain
            @test old.schema === 25
            @test old.configuration.solver_policy ===
                  :newton_forward_jv_gmres_boris_chain_right_armijo_v1
            solver_policy = :newton_forward_jv_gmres_boris_chain_right_armijo_v2
        else
            @test old.schema === 1
            @test old.configuration.solver_policy ===
                  :newton_forward_jv_gmres_identity_armijo_v1
            solver_policy = :newton_forward_jv_gmres_identity_armijo_v2
        end
        return (; old..., configuration = (; old.configuration..., solver_policy))
    elseif case in (:generic, :planar)
        @test old.schema_version === 1
        @test !any(k -> haskey(old, k), (:schedule_policy, :species_stride, :last_species_dt))
        return (;
            old...,
            schema_version = 2,
            schedule_policy = 1,
            species_stride = [1, 0],
            last_species_dt = [1 / 8, 0.0],
        )
    end
    thermal = case === :thermal
    @test old.schema_version === (thermal ? 10 : 9)
    mover =
        thermal ? :synchronized_boris_whitney_rt0_thermal_inflow_contact_v12 :
        :synchronized_boris_whitney_rt0_opening_contact_v11
    return (; old..., schema_version = thermal ? 12 : 11, mover)
end

function check_solution(case, s, step, tolerance)
    if case in (:generic, :planar)
        # Stationary ions and a uniform transverse field reduce each kick to
        # v -= E*(previous + h)/2, then Ampere gives E += h*v. All terms
        # are dyadic and the first velocity is at time zero.
        field, v, previous = 1 // 4, 0 // 1, 0 // 1
        for h in (1 // 8, 1 // 8, 1 // 16, 1 // 16)[1:2step]
            v -= field * (previous + h) / 2
            field += h * v
            previous = h
        end
        electric = case === :generic ? s.fields.E[2] : s.fields.Ey
        @test all(==(field), electric)
        @test all(==(v), s.species[1].v[2])
        @test all(iszero, s.species[2].v[2])
        @test s.last_species_dt == [previous, 0]
        @test s.step == step && s.time == (step == 1 ? 1 / 4 : 3 / 8)
    elseif case in YEE_CASES
        # Two moving species give dE/dt = -2u and du/dt = E for the
        # positive species. Solve both midpoint equations together.
        h, field, u = 1 // 8, 1 // 4, 0 // 1
        a = h^2 / 2
        for _ = 1:step
            next = ((1 - a) * field - 2h * u) / (1 + a)
            u += h * (field + next) / 2
            field = next
        end
        # Both residual scales are one. The infinity norms of the inverse
        # midpoint matrix and of the step are each below two for this h.
        bound = 4 * (tolerance + eps())
        @test maximum(abs, s.fields.E[2] .- field) <= bound
        for ps in s.species
            @test maximum(abs, ps.v[2] .- ps.q * u) <= bound
        end
        @test s.step == step && s.time == step * h
    elseif case in HYBRID_CASES
        # Counterstreaming identical ions have zero average flow. With uniform
        # Bx=1 and E=0 their transverse velocities follow the Cayley rotation.
        legs = case === :chain ? 2 : 1
        t = big(1) // (16legs)
        a, b = (1 - t^2) / (1 + t^2), 2t / (1 + t^2)
        y, z = 1 // 4, 0 // 1
        for _ = 1:(step*legs)
            y, z = a * y + b * z, a * z - b * y
        end
        # The rotation preserves the two-norm. The two components accumulate
        # at most sqrt(2) times the scaled velocity residual per leg, plus
        # rounding of the Boris map and the unit-scale average flow.
        bound = 4legs * (tolerance + 16eps())
        for (ps, direction) in zip(s.species, (-1, 1))
            @test maximum(abs, ps.v[2] .- Float64(direction * y)) <= bound
            @test maximum(abs, ps.v[3] .- Float64(direction * z)) <= bound
        end
        @test maximum(abs, s.fields.B[1] .- 1) <= bound
        @test maximum(a -> maximum(abs, a), s.fields.E) <= bound
        @test s.step == step && s.time == step / 8
    else
        # Each launch adds one consecutive ID and leaves the opposite
        # charge on the wall. No flight reaches the far plate in two steps.
        thermal = case === :thermal
        particles = s.particles
        @test length.(getproperty.(particles, :id)) == [1 + step, 1 + thermal * step]
        @test sort(vcat((ps.id for ps in particles)...)) == 1:(2+(1+thermal)*step)
        @test last(particles[1].x[1]) == 2OPEN_STEP
        @test iszero(sum(s.sourced.charge))
        @test s.sourced.field.step == step && s.sourced.field.time == step * OPEN_STEP
        if thermal
            @test only(s.thermal_schedule).count == step
            @test last(particles[2].tag) == 7
        end
    end
end

function check_reader(sha, case)
    raw, archive = "results/$case.chk", "results/$case.run"
    old = deserialize(raw)
    loaded = load_archive(archive)
    @test loaded.meta.git_commit == sha
    @test loaded.meta.rng_seed == SEED
    @test isempty(differences(contents(old), contents(loaded.state)))
    expected = expected_record(case, old)
    formats = ((load_checkpoint!, raw), (load_archive!, archive))
    next = map(formats) do (restore!, path)
        models = build(case; destination = true)
        restore!(models..., path)
        current = H._checkpoint_state(models...)
        @test isempty(differences(contents(expected), contents(current)))
        implicit = case in YEE_CASES || case in HYBRID_CASES
        tolerance = implicit ? current.last_report.tolerance : 0.0
        check_solution(case, current, 1, tolerance)
        advance!(case, models, 2)
        result = H._checkpoint_state(models...)
        implicit && (tolerance += result.last_report.tolerance)
        check_solution(case, result, 2, tolerance)
        return saved_state(models...)
    end
    @test isempty(differences(next...))
    println("Restored and advanced ", case, " in both formats")
end

println((; julia = VERSION, reader_or_writer = revision(pkgdir(H)), threads = Threads.nthreads()))
println((; fftw = Base.pkgversion(H.FFTW), spectral = Base.pkgversion(H.SpectralOperators)))
if length(ARGS) == 2 && ARGS[1] == "write"
    sha = ARGS[2]
    write_records(sha, Dict(WRITERS)[sha])
else
    isempty(ARGS) && error("Provide at least one historical checkout")
    mkpath("results")
    @testset "Writer at $root" for root in ARGS
        sha = revision(root)
        cases = Dict(WRITERS)[sha]
        run_writer(root, sha, @__FILE__)
        @testset "$case" for case in cases
            check_reader(sha, case)
        end
    end
end
