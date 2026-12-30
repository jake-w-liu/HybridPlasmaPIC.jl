# States of the toroidal annulus that are saved, restored or refused. The other files of this
# model test its physics.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing. Loops avoid compiled code for
# each type of record.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
const H = HybridPlasmaPIC

const TORUS = (; R0 = 3.0, r_inner = 0.5, r_outer = 1.0)
const SHAPE =
    (; elongation = 1.5, Z0 = 0.5, vertical_shift = 0.25, radial_shift = 0.25, triangularity = 0.25)
const BATH = (; number_density = 0.5, heat_capacity = 4.0, initial_temperature = 1.0)
const PROFILE = [0.25 + j / 16 + k / 32 for j = 1:5, k = 1:3]
const STEP = 1 / 32

# Two populations in the vacuum field 1/R with a uniform pressure, and one without markers. The
# last marker has no weight and flies towards the outer wall.
function plasma(; shape = (;), uniform = false, weight = 1, options...)
    mesh = ToroidalAnnulusGrid((3, 5, 3); TORUS..., shape...)
    ions = [ParticleSet{3,Float64}(30; q = k, m = 2k - 1) for k = 1:2]
    for (k, p) in enumerate(ions)
        load_toroidal_annulus_cold!(p, mesh; number_density = 1 / k)
        foreach(c -> p.v[c] .= cos.((c + k) .* (1:30)) ./ 8, 1:3)
        uniform && fill!(p.weight, 1)
        p.weight .*= weight
    end
    ions[2].weight[30], ions[2].v[1][30] = 0, 4
    push!(ions, ParticleSet{3,Float64}(0))
    settings = (; pe0 = 0.25, pressure_reservoir = (BATH, PROFILE), options...)
    return ToroidalAnnulusHybridPIC(mesh, ions; settings...), ions
end

# The same run after its first step.
function advanced()
    st, ions = plasma()
    step!(init!(st, ions), ions, STEP)
    return st, ions
end

# Copy an immutable record with some new values.
function change(record; changes...)
    new, fields = values(changes), Any[]
    for name in fieldnames(typeof(record))
        push!(fields, getfield(isdefined(new, name) ? new : record, name))
    end
    return typeof(record)(fields...)
end

@testset "A run restarts bit for bit" begin
    check_restart(() -> init!(first(plasma())), st -> step!(st, st.owners, STEP))
end

@testset "The latest interval must advance the annular clock" begin
    st, ions = advanced()
    step!(st, ions, STEP)
    saved = H._checkpoint_state(st, ions)
    before = contents(saved)
    # Even the nearest earlier clock remains below this time after adding STEP.
    time = 2.0^55
    @test prevfloat(time) + STEP < time
    damaged = (; saved..., time, last_report = change(saved.last_report; time))
    @test !isempty(differences(contents(damaged), before))
    @test_throws "cannot advance the recorded clock" H._restore_checkpoint_state!(st, damaged)
    @test isempty(differences(contents(H._checkpoint_state(st, ions)), before))
    @test H._restore_checkpoint_state!(st, saved) === st
end

@testset "Finite pressure stores pay all thermal work without a prescribed face" begin
    for contact in ((BATH, nothing), (nothing, BATH), (BATH, BATH))
        mesh = ToroidalAnnulusGrid((3, 5, 3); TORUS...)
        ions = [ParticleSet{3,Float64}(30)]
        load_toroidal_annulus_cold!(only(ions), mesh; number_density = 1)
        beta0 = ntuple(_ -> zeros(mesh.n), 3)
        st = ToroidalAnnulusHybridPIC(mesh, ions; beta0, pe0 = 0.0, pressure_reservoir = contact)
        init!(st, ions)
        for _ = 1:2
            step!(st, ions, STEP)
        end
        d = toroidal_annulus_diagnostics(st)
        @test iszero(d.cumulative_controller_work)
        @test iszero(d.pressure_bath.cumulative_external_controller_work)
        saved = H._checkpoint_state(st, ions)
        before = contents(saved)
        phase = saved.pressure_bath
        shift = map(r -> r === nothing ? 0 : 1, contact)
        damaged = change(phase; opening = phase.opening .+ shift, energy = phase.energy .+ shift)
        message = "pressure bath cumulative contact work differs"
        @test_throws message H._restore_checkpoint_state!(st, (; saved..., pressure_bath = damaged))
        @test isempty(differences(contents(H._checkpoint_state(st, ions)), before))
        @test H._restore_checkpoint_state!(st, saved) === st
        st.pressure_bath = damaged
        @test_throws message toroidal_annulus_diagnostics(st)
        @test_throws message H._checkpoint_state(st, ions)
        @test_throws message step!(st, ions, STEP)
        st.pressure_bath = phase
        @test isempty(differences(contents(H._checkpoint_state(st, ions)), before))
    end
    # Prescribed pressure can supply the work that a finite side does not.
    st, ions = advanced()
    step!(st, ions, STEP)
    d = toroidal_annulus_diagnostics(st)
    @test !iszero(d.pressure_bath.cumulative_external_controller_work)
    @test iszero(d.pressure_bath.combined_accounting_defect)
    @test H._restore_checkpoint_state!(st, H._checkpoint_state(st, ions)) === st
end

@testset "Intermediate wall rates and powers respect the pressure contacts" begin
    for (contact, nu, transfer) in (
        ((nothing, nothing), (1, 0), 0),
        ((0.25, 0.25), (0, 0), 1),
        ((0, 0), (1, 1), 1),
        ((0.25, PROFILE), (1, 1), 100),
        ((PROFILE, 0.25), (1, 1), 100),
    )
        mesh = ToroidalAnnulusGrid((3, 5, 3); TORUS..., SHAPE...)
        ions = [ParticleSet{3,Float64}(30)]
        load_toroidal_annulus_cold!(only(ions), mesh; number_density = 1)
        beta0 = ntuple(_ -> zeros(mesh.n), 3)
        st = ToroidalAnnulusHybridPIC(mesh, ions; beta0, pe0 = 0.25, pressure_reservoir = contact)
        step!(init!(st, ions), ions, STEP)
        saved = H._checkpoint_state(st, ions)
        before = contents(saved)
        report = saved.last_report
        stage = report.stages[3]
        @test all(iszero, stage.nu) && all(iszero, stage.thermal_controller)
        # Equal and opposite wall exchanges preserve the total RK power.
        changed = change(stage; nu, thermal_controller = (transfer, -transfer))
        stages = Base.setindex(report.stages, changed, 3)
        bad = change(report; stages)
        msg = "annular pressure contact"
        @test_throws msg H._restore_checkpoint_state!(st, (; saved..., last_report = bad))
        @test isempty(differences(contents(H._checkpoint_state(st, ions)), before))
        st.last_report = bad
        @test_throws msg toroidal_annulus_diagnostics(st)
        @test_throws msg H._checkpoint_state(st, ions)
        @test_throws msg step!(st, ions, STEP)
        st.last_report = report
        @test isempty(differences(contents(H._checkpoint_state(st, ions)), before))
        @test step!(st, ions, STEP) === st
    end
end

@testset "Steps outside the scheme change nothing" begin
    st, ions = advanced()
    before, report = saved_state(st, ions), deepcopy(st.last_report)
    @test step!(st, ions, 0.0) === st && isempty(differences(saved_state(st, ions), before))
    @test isequal(st.last_report, report) && hash(st.last_report) == hash(report)
    @test !isequal(report, change(report; step = 2))
    for (message, dt) in (
        "dt must be finite" => NaN,
        "dt must be nonnegative" => -STEP,
        "must survive conversion" => big"1e-400",
        "does not advance the clock" => 1e-300,
        "leaves its admitted radial interval" => 0.25,
        # The electrons renew the pressure at the inner wall with the frequency 0.42.
        "exceeds the SAT-only relaxation bound" => 4.0,
    )
        check_rejected(() -> step!(st, ions, dt), message, st, ions)
    end
    shifted = view([ions[1:1]; ions], Base.IdentityUnitRange(2:4))
    @test_throws "offset arrays are not supported" step!(st, shifted, STEP)
    @test_throws "initialize the annular hybrid" step!(plasma()..., STEP)
end

@testset "Only one operation runs at a time" begin
    st, _ = advanced()
    state, nowhere = H._checkpoint_state(st), joinpath("missing", "file")
    st._busy[] = true
    operations = (
        init!,
        st -> step!(st, st.owners, STEP),
        toroidal_annulus_diagnostics,
        H._checkpoint_state,
        st -> H._restore_checkpoint_state!(st, state),
        st -> save_checkpoint(nowhere, st),
        st -> load_checkpoint!(st, nowhere),
        st -> archive_run(nowhere, st),
        st -> load_archive!(st, nowhere),
    )
    for operation in operations
        @test_throws "already has an active operation" operation(st)
    end
    # A refused operation does not end the running one.
    @test st._busy[]
end

@testset "A model that was changed by hand is refused" begin
    run = advanced()
    report!(st; changes...) = st.last_report = change(st.last_report; changes...)
    function endpoint!(st; changes...)
        st.last_endpoint = change(st.last_endpoint; changes...)
        report!(st; endpoint = st.last_endpoint)
    end
    # Equal shifts of a power and of its defects keep a receipt consistent in itself.
    function shift!(st, names...)
        shifted(x) = x isa Tuple ? x .+ (1, 0) : x + 1
        endpoint!(st; (name => shifted(getfield(st.last_endpoint, name)) for name in names)...)
    end
    function stage!(st; changes...)
        first_stage = change(st.last_report.stages[1]; changes...)
        report!(st; stages = (first_stage, st.last_report.stages[2:4]...))
    end
    bath!(st; changes...) = st.pressure_bath = change(st.pressure_bath; changes...)
    share_rates!(work) =
        work.endpoint_rate = change(work.endpoint_rate; particles = copy(work.rates[1].particles))
    empty = zeros(1, 1, 1)
    changes = (
        "bath phase differs from its contacts" => (st, _) -> st.pressure_bath = nothing,
        "fixed population layout changed" => (_, ions) -> pop!(ions),
        "radius cache changed" => (st, _) -> st.mesh.r[2] += 1,
        "fixed configuration changed" => (st, _) -> st._weights[1][1] *= 2,
        "fixed configuration changed" => (st, _) -> st.pressure_reservoir[2][1] *= 2,
        "owner/component/count binding" => (_, ions) -> ions[1] = deepcopy(ions[1]),
        "positive q/m and nonnegative weights" => (_, ions) -> ions[1].v[1][1] = NaN,
        "leaves its admitted radial interval" => (_, ions) -> ions[1].x[1][1] = 1,
        "original particle factors/weights" => (_, ions) -> ions[1].weight[1] *= 2,
        "stage population layout changed" => (st, _) -> pop!(st.work.old.species),
        "stage field geometry changed" =>
            (st, _) -> st.work.trial = change(st.work.trial; pe = empty),
        "stage count changed" =>
            (st, _) -> foreach(pop!, H._tah_particle_arrays(st.work.trial.species[1])),
        "particle array v1 must use one-based axes" =>
            (st, _) -> pop!(st.work.trial.species[1].v[1]),
        "particle array v1 must use one-based axes" => (_, ions) -> pop!(ions[1].v[1]),
        "rate population layout changed" => (st, _) -> pop!(st.work.endpoint_rate.particles),
        "rate field geometry changed" =>
            (st, _) -> st.work.endpoint_rate = change(st.work.endpoint_rate; pe = empty),
        "particle-rate geometry changed" =>
            (st, _) -> pop!(st.work.endpoint_rate.particles[1].v[1]),
        "work/field geometry changed" => (st, _) -> st.work.divue = empty,
        "inactive transport scratch changed" => (st, _) -> st.work.zero_current[1][1] = 1,
        "geometry roles overlap" => (st, _) -> st.work.divue = st.work.divbeta,
        "geometry roles overlap" => (st, _) -> st.work.divue = st.mesh.op.temp,
        "geometry roles overlap" => (st, _) -> st._weights[1] = st.owners[1].weight,
        "geometry roles overlap" => (st, _) -> st._configuration = H._tah_configuration(st),
        "geometry roles overlap" =>
            (st, _) -> st.work.trial = change(st.work.trial; species = copy(st.owners)),
        "geometry roles overlap" => (st, _) -> share_rates!(st.work),
        "primary fields changed; call init!" => (st, _) -> st.fields.pe[1] += 1,
        "values/provenance changed; call init!" => (_, ions) -> ions[1].id[1] += 1,
        "turns must be half-open" =>
            (st, ions) -> ions[1].x[2][1] = st._committed.species[1].x[2][1] = 1,
        "synchronous phase/accounting is invalid" => (st, _) -> st.time = NaN,
        "synchronous energy ledger is inconsistent" => (st, _) -> st.controller_work += 1,
        "inconsistent source/work/admission" =>
            (st, _) -> st.last_endpoint = change(st.last_endpoint; lorentz_defect = 1),
        "endpoint duration differs" => (st, _) -> st.last_dt *= 2,
        "carries completed-step history" => (st, _) -> st.step = 0,
        "lacks a real positive completed interval" => (st, _) -> st.last_report = nothing,
        "report has invalid phase/reservoirs" => (st, _) -> report!(st; step = 2),
        "stage durations differ" => (st, _) -> stage!(st; dt = STEP / 2),
        "inconsistent source/work/admission" => (st, _) -> stage!(st; lorentz_defect = 1),
        "complete step energy ledger" => (st, _) -> report!(st; controller_work = 1),
        "report differs from its current primary" =>
            (st, _) -> report!(st; endpoint = st.last_report.stages[1]),
        "first completed interval/history" =>
            (st, _) -> (st.time = 2STEP; report!(st; time = 2STEP)),
        "unadvanced annular RF phase has work" => (st, _) -> st.rf_elapsed = 1,
        "bath initial energy differs" => (st, _) -> bath!(st; opening = (5, 0)),
        "differs from recorded thermal contact work" => (st, _) -> bath!(st; energy = (5, 0)),
        "fixed annular pressure reservoir carries" => (st, _) -> bath!(st; energy = (4, 1)),
        "source/pressure field differs" => (st, _) -> st.fields.n[1] *= 2,
        "failed its relative refresh gate" => (st, _) -> st.fields.B[1][1] += 1,
        "contact powers/relaxation differ" => (st, _) -> shift!(st, :nu),
        "divergence source allowance" => (st, _) -> shift!(st, :divergence_tolerance),
        "power/defect failed its source-work" =>
            (st, _) -> shift!(st, :kinetic_power, :lorentz_defect, :balance_defect),
    )
    for (message, change!) in changes
        st, ions = deepcopy(run)
        change!(st, ions)
        @test_throws message step!(st, ions, STEP)
    end
    # Raw, archive and in-memory writers must still reconstruct the
    # endpoint before publishing, even when the ledger is self-consistent.
    mktempdir() do dir
        file = joinpath(dir, "prior")
        for (message, change!) in changes[(end-4):end]
            st, ions = deepcopy(run)
            change!(st, ions)
            @test_throws message H._checkpoint_state(st, ions)
            for writer in (save_checkpoint, archive_run)
                write(file, "prior contents")
                @test_throws message writer(file, st, ions)
                @test read(file, String) == "prior contents"
            end
        end
    end
    # Such a model cannot be saved either.
    st, ions = deepcopy(run)
    ions[1].id[1] += 1
    @test_throws "values/provenance changed; call init!" H._checkpoint_state(st)

    # A new start accepts other fields and ions, as long as the scheme can represent them.
    scale!(st, ions, factor) = foreach(a -> a .*= factor, (st.beta..., ions[1].v..., ions[2].v...))
    starts = (
        "positive q/m and nonnegative weights" => (_, ions) -> ions[1].v[1][1] = NaN,
        "primary field/pressure stage is invalid" => (st, _) -> st.fields.pe[1] = -1,
        # A uniform flux has no divergence, but the faces of the walls keep theirs.
        "physical-divergence gate" => (st, _) -> st.beta[1] .+= 1,
        "Ohm field is not finite" => (st, ions) -> scale!(st, ions, 1e200),
        "Ohm field underflows as a whole" =>
            (st, ions) -> (st.fields.pe .= 0; scale!(st, ions, 1e-160)),
    )
    for (message, change!) in starts
        st, ions = deepcopy(run)
        change!(st, ions)
        @test_throws message step!(init!(st, ions), ions, STEP)
    end
    # A step that fails in a later stage changes nothing. The flow carries the pressure of a
    # single node away from its neighbours.
    st, ions = deepcopy(run)
    st.fields.pe .= 0
    st.fields.pe[2, 1, 1] = 1
    init!(st, ions)
    check_rejected("RK pressure must remain nonnegative", st, ions) do
        step!(st, ions, STEP)
    end
    # This bath is warmer than the plasma and holds almost no heat.
    small = (; BATH..., heat_capacity = 2.0^-20)
    st, ions = plasma(; pressure_reservoir = (small, PROFILE))
    init!(st, ions)
    check_rejected("negative or nonfinite trial energy", st, ions) do
        step!(st, ions, STEP)
    end
    # A refused start leaves the last run as it was.
    st, ions = deepcopy(run)
    st.beta[2][2, 1, 1] += 1
    held() = contents(st.beta, st.fields, st.last_report, st.time, st.step, ions)
    before = held()
    @test_throws "physical-divergence gate" init!(st, ions)
    @test isempty(differences(held(), before))
    @test_throws "density must be positive" init!(plasma(; weight = 0)...)
    @test_throws "reciprocal density is outside" init!(plasma(; weight = 1e-310)...)
    # A plasma without any energy stays at rest.
    st, ions = run
    st.fields.pe .= 0
    scale!(st, ions, 0.0)
    step!(init!(st, ions), ions, STEP)
    @test st.step == 1 && sum(st.last_report.after) == st.initial_energy == 0
    @test H._checkpoint_state(st).initial_energy == 0
end

@testset "A damaged state is refused" begin
    st, _ = advanced()
    state, before = H._checkpoint_state(st), saved_state(st)
    alias = unsafe_wrap(Array, pointer(st.beta[1]), (3, 5, 3))
    ions(s; changes...) = (; species = [merge(s.species[1], values(changes)), s.species[2:3]...])
    function wider(s)
        last_endpoint = change(s.last_endpoint; divergence_tolerance = 1)
        last_report = change(s.last_report; endpoint = last_endpoint)
        return merge(s, (; last_endpoint, last_report))
    end
    function edited_divergence(s)
        # The value passes the admission bound and agrees across the two
        # reports, but it is not the measured divergence of this endpoint.
        divergence = s.last_endpoint.divergence_tolerance
        @test s.last_endpoint.divergence < divergence
        last_endpoint = change(s.last_endpoint; divergence)
        last_report = change(s.last_report; endpoint = last_endpoint)
        return merge(s, (; last_endpoint, last_report))
    end
    damages = (
        "keys/schema do not match" => s -> s[(:integrator, :schema)],
        "unsupported annular checkpoint family" => s -> merge(s, (; schema = 0)),
        "pressure bath phase differs" => s -> merge(s, (; pressure_bath = nothing)),
        "phase/receipt/exact-ledger types differ" => s -> merge(s, (; time = 0.0f0)),
        "ordered population layout differs" => s -> merge(s, (; species = s.species[1:1])),
        "precision/ordinary storage differs" => s -> merge(s, ions(s; q = 1.0f0)),
        "population factors/count/weights" => s -> merge(s, ions(s; q = 2.0)),
        "saved turns must be half-open" => s -> (s.species[1].x[2][1] = 1; s),
        "field precision/storage differs" => s -> merge(s, (; beta = Array{Float32}.(s.beta))),
        "need finite matching arrays" => s -> (s.beta[2][1] = NaN; s),
        "need finite matching arrays" => s -> (s.fields.n[1] = 0; s),
        "need finite matching arrays" => s -> (s.fields.ninv[1] = 0; s),
        "need finite matching arrays" => s -> (s.fields.pe[1] = -1; s),
        "geometry roles overlap" => s -> merge(s, ions(s; x = s.species[1].x[[1, 2, 2]])),
        "retains live mutable storage" => s -> merge(s, (; st.last_report)),
        "overlaps live public/private" => s -> merge(s, (; beta = (alias, s.beta[2:3]...))),
        "failed its relative refresh gate" => s -> (s.fields.E[1][1] += 1; s),
        "synchronous energy ledger is inconsistent" => s -> (s.beta[1][1] += 1; s),
        "synchronous energy ledger is inconsistent" =>
            s -> merge(s, (; controller_work = s.controller_work + 1)),
        "divergence source allowance" => wider,
        "endpoint divergence differs" => edited_divergence,
    )
    for (message, damage) in damages
        @test_throws message H._restore_checkpoint_state!(st, damage(deepcopy(state)))
    end
    others, foreign = deepcopy(st.owners), merge(state, (; schema = 0))
    @test_throws "owner/component/count" H._restore_checkpoint_state!(st, others, state)
    # The writer checks a state before it touches a file.
    @test_throws "unsupported annular checkpoint" H._validate_checkpoint_state(foreign, st)
    @test isempty(differences(saved_state(st), before))
    # A good state also replaces ions that were changed by hand.
    p = st.owners[1]
    foreach(array -> fill!(array, 1), H._tah_particle_arrays(p))
    p.q = p.m = 5
    H._restore_checkpoint_state!(st, state)
    @test isempty(differences(saved_state(st), before))
end

@testset "A state fits only an equal model" begin
    # With equal weights the models differ only in their settings.
    model(; options...) = first(plasma(; uniform = true, options...))
    settings = Any[model()._configuration]
    for name in keys(SHAPE), shift in (0, 1 / 16)
        shape = NamedTuple{(name,)}((SHAPE[name] + shift,))
        push!(settings, model(; shape)._configuration)
    end
    @test allunique(settings)
    state = H._checkpoint_state(init!(model(; shape = SHAPE)))
    changes = (
        ((; shape = (; SHAPE..., k => v + 1 / 16)) for (k, v) in pairs((; TORUS..., SHAPE...)))...,
        (; closure = EvolvingElectrons(2.0)),
        (; weight = 2),
        (; div_rtol = 1e-6),
        (; div_atol = 1e-6),
        (; refresh_rtol = 1e-6),
        (; pressure_reservoir = ((; BATH..., number_density = 1.0), PROFILE)),
        (; pressure_reservoir = ((; BATH..., heat_capacity = 1.0), PROFILE)),
        (; pressure_reservoir = ((; BATH..., initial_temperature = 0.5), PROFILE)),
        (; pressure_reservoir = (BATH, 2 .* PROFILE)),
        (; pressure_reservoir = (BATH, nothing)),
    )
    for setting in changes
        other = model(; shape = SHAPE, setting...)
        @test_throws "fixed geometry/source/closure" H._restore_checkpoint_state!(other, state)
    end
end

@testset "Models without a valid plasma are refused" begin
    mesh = ToroidalAnnulusGrid((3, 5, 3); TORUS...)
    function marker(; count = 1, x = 0.25, options...)
        p = ParticleSet{3,Float64}(count; options...)
        foreach(d -> fill!(p.x[d], x), 1:3)
        return p
    end
    build(ions = [marker()]; options...) = () -> ToroidalAnnulusHybridPIC(mesh, ions; options...)
    crowd = marker(; count = 45)
    reservoirs(setting, pressure = PROFILE) =
        H._tah_reservoirs_at_initialization(setting, pressure, mesh)
    faces(inner, others...) = () -> reservoirs((inner, others...))
    # Indices that start at two.
    from_two(count) = Base.IdentityUnitRange(2:(count+1))
    bent = deepcopy(mesh)
    bent.r[2] += 1
    vacuum = toroidal_annulus_vacuum_flux(mesh)
    # A constant flux function with F = 1 has the field of the default.
    pressure = (psi = [-1.0, 1.0], values = [0.5, 0.5])
    equilibrium = (; R = [1.0, 5.0], Z = [-2.0, 2.0], psi = zeros(2, 2), F = 1.0, pressure)
    imported, default = build(; axisymmetric_equilibrium = equilibrium)(), build()()
    @test imported.beta == default.beta == vacuum
    @test default.pressure_reservoir == (nothing, nothing)
    @test all(==(0.5), imported.fields.pe) && all(==(0.0), default.fields.pe)
    @test build(; pe0 = zeros(3, 5, 3))().fields.pe == default.fields.pe
    @test build(; div_rtol = 0.0, div_atol = 1.0)().div_atol == 1
    pe = reshape(collect(1.0:45.0), 3, 5, 3)
    @test reservoirs(:initial_trace, pe) == (pe[1, :, :], pe[3, :, :])
    @test reservoirs((nothing, 0.5)) == (nothing, 0.5)
    check_inputs(
        "requires grid-precision EvolvingElectrons" =>
            build(; closure = EvolvingElectrons{Float32}(2)),
        "radius cache changed" => () -> ToroidalAnnulusHybridPIC(bent, [marker()]; beta0 = vacuum),
        "requires at least one population" => build([]),
        "offset arrays are not supported" => build(view([marker(), marker()], from_two(1))),
        "require grid-precision ordinary 3D host" => build([ParticleSet{3,Float32}(1)]),
        "positive q/m and nonnegative weights" => build([marker(; q = 0)]),
        "positive q/m and nonnegative weights" => build([marker(; m = 0)]),
        "leaves its admitted radial interval" => build([marker(; x = 1.0)]),
        "outside its logical domain" =>
            () -> H._particle_cell_position(marker(; x = 1.0), mesh, 1, 1),
        "supply beta0 or axisymmetric_equilibrium" =>
            build(; beta0 = vacuum, axisymmetric_equilibrium = equilibrium),
        "supply pe0 or the equilibrium" =>
            build(; pe0 = 0.5, axisymmetric_equilibrium = equilibrium),
        "beta0 requires matching finite" => build(; beta0 = pe),
        "initial pressure must be finite and non-negative" => build(; pe0 = -1.0),
        "nonzero annular pressure disappears" => build(; pe0 = big"1e-400"),
        "pe0 requires matching nonnegative" => build(; pe0 = -pe),
        "div_rtol must be finite and non-negative" => build(; div_rtol = -1.0),
        "div_atol must be finite and non-negative" => build(; div_atol = -1.0),
        "refresh_rtol must be finite and positive" => build(; refresh_rtol = 0.0),
        "below one with positive allowance" => build(; div_rtol = 0.0),
        "below one with positive allowance" => build(; div_rtol = 1.0),
        "below one with positive allowance" => build(; refresh_rtol = 1.0),
        "geometry roles overlap" => build(; beta0 = vacuum[[1, 1, 3]]),
        "geometry roles overlap" => build([crowd]; pe0 = reshape(crowd.weight, 3, 5, 3)),
        "pressure reservoirs require two faces" => faces(0.0),
        "offset arrays are not supported" => () -> reservoirs(from_two(2)),
        "offset arrays are not supported" => faces(0.0, view([PROFILE; PROFILE], from_two(5), :)),
        "requires a scalar, face matrix or finite bath" => faces(0.0, "1"),
        "must match the transverse nodes" => faces(0.0, PROFILE'),
        "reservoir values must be real" => faces(0.0, PROFILE .+ 0im),
        "reservoir must be finite and non-negative" => faces(-1.0, 0.0),
        "nonzero pressure reservoir disappears" => faces(big"1e-400", 0.0),
        "requires number_density, heat_capacity" => faces((; number_density = 1.0), 0.0),
        "number density must be finite and positive" =>
            faces((; BATH..., number_density = 0.0), 0.0),
        "heat capacity must be finite and positive" => faces((; BATH..., heat_capacity = 0.0), 0.0),
        "must be finite and non-negative" => faces((; BATH..., initial_temperature = -1.0), 0.0),
    )
end

@testset "The live annular clock belongs to the published phase" begin
    st, ions = advanced()
    step!(st, ions, STEP)
    old = st.last_report
    st.time = 3STEP
    st.last_report = change(old; time = st.time)
    @test_throws "clock changed" H._checkpoint_state(st, ions)
    @test_throws "clock changed" step!(st, ions, STEP)
    @test st.step == 2
    st.time = 2STEP
    st.last_report = old
    step!(st, ions, STEP / 64)
    @test H._checkpoint_state(st, ions).time == 2STEP + STEP / 64
end
