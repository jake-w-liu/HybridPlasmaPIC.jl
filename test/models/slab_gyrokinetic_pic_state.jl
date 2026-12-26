# What the slab model accepts as input, as its live state and as a checkpoint. The tests of its
# steps are in slab_gyrokinetic_pic.jl and, with collisions, in slab_gyrokinetic_pairs.jl and
# slab_gyrokinetic_em.jl.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# Two ions, and two markers whose charge decides whether the whole is neutral.
function markers(charge)
    species = [GyrocentreSet{Float64}(2; q, m) for (q, m) in ((1, 2), (charge, 1))]
    for (k, p) in enumerate(species)
        foreach(d -> p.X[d] .= (0.3k + d / 4, 1.1k + d / 8), 1:3)
        p.vpar .= (0.5, -0.25)
        p.mu .= 0.125k
    end
    return species
end
const CELLS, L = (3, 3, 3), (3.0, 4.0, 5.0)
function slab(species; cells = CELLS, lengths = L, grid = FourierGrid(cells, lengths), options...)
    return SlabGyrokineticPIC(grid, species; B0 = 1.0, nring = 3, options...)
end
ions(; options...) = slab(markers(1); Te = 2.0, options...)
neutral(; options...) = slab(markers(-1); permittivity = 0.25, options...)

const LOCAL, FLR = (; polarization = :local_perpendicular), (; polarization = :maxwellian_flr)
const GUIDE = (; mirror_amplitude = 0.5, mirror_y_amplitude = 0.5)
const SHEAR = (; GUIDE..., LOCAL..., mirror_x_shear = (mode = 1, phase_turns = 0.125))
const MAGNETIC = (; permeability = 0.5)
const RATE, RING = (; pair_collision_rate = 1.0), (; pair_collision_law = :fixed_ring_parallel)
const CROSS = (; pair_collision_populations = (1, 2))
const WEIGHTED = (; pair_collision_weighting = :weighted)
const CHANNEL = (; pair_collision_channels = ((populations = (1, 2), rate = 1.0),))

@testset "The defaults are those of the documentation" begin
    st = SlabGyrokineticPIC(FourierGrid((3, 3, 3), (3.0, 4.0, 5.0)), markers(1); B0 = 1, Te = 2)
    @test (st.nring, st.e, st.field_rtol, st.field_atol) == (16, 1, sqrt(eps()), 0)
    @test eltype(st.owners[1]) == Float64 && nparticles(st.owners[1]) == 2
end

@testset "The constructors name each unusable input" begin
    # The same ions with one damaged array, charge or mass.
    function spoiled(change)
        species = markers(1)
        species[1] = something(change(species[1]), species[1])
        return slab(species; Te = 2.0)
    end
    with(p; vpar = p.vpar, q = p.q, m = p.m) =
        GyrocentreSet{Float64}(p.X, vpar, p.mu, p.weight, p.id, p.tag, q, m)
    # A charge so large that the radius of the ring vanishes in Float64.
    function pointlike()
        species = [GyrocentreSet{Float64}(1; q) for q in (1e200, -1e200)]
        foreach(p -> fill!(p.mu, 1e-300), species)
        return slab(species; permittivity = 1.0)
    end
    # A grid whose last buffer is too large.
    function misfit()
        grid = FourierGrid(CELLS, L)
        fields = ntuple(i -> getfield(grid, i), nfields(grid) - 1)
        return FourierGrid(fields..., zeros(ComplexF64, 4, 3, 3))
    end
    species = markers(1)
    shifted = view([species; species], Base.IdentityUnitRange(3:4))
    check_inputs(
        "gyrocentres require nearest rounding" =>
            () -> without_subnormals(() -> GyrocentreSet{Float64}(1)),
        "slab gyrokinetics requires" => () -> without_subnormals(() -> slab(species; Te = 2.0)),
        "q must remain nonzero" => () -> GyrocentreSet{Float64}(1; q = 0),
        "m must be finite and positive" => () -> GyrocentreSet{Float64}(1; m = 0),
        "component counts differ" => () -> spoiled(p -> (pop!(p.vpar); nothing)),
        "must be finite and nonzero" => () -> spoiled(p -> with(p; q = 0.0)),
        "mass finite and positive" => () -> spoiled(p -> with(p; m = 0.0)),
        "physical values must be finite" => () -> spoiled(p -> (p.vpar[1] = NaN; nothing)),
        "must be nonnegative" => () -> spoiled(p -> (p.mu[1] = -1; nothing)),
        "must be nonnegative" => () -> spoiled(p -> (p.weight[1] = -1; nothing)),
        "roles must be independent" => () -> spoiled(p -> with(p; vpar = p.mu)),
        "at least three cells per axis" => () -> ions(; cells = (3, 2, 3)),
        "Fourier buffers must be matching" => () -> ions(; grid = misfit()),
        "offset arrays are not supported" => () -> slab(shifted; Te = 2.0),
        "at least one gyrocentre population" => () -> slab(GyrocentreSet{Float64}[]),
        "must match grid precision" => () -> slab([GyrocentreSet{Float32}(1)]),
        "B0 must be finite and positive" => () -> ions(; B0 = 0.0),
        "e must be finite and positive" => () -> ions(; e = 0.0),
        "use permittivity without Te" => () -> neutral(; Te = 2.0),
        "permittivity must be strictly positive" => () -> neutral(; permittivity = 0.0),
        "require a positive Te" => () -> slab(markers(1)),
        "Te must be finite and positive" => () -> ions(; Te = 0.0),
        "nring must be at least three" => () -> ions(; nring = 2),
        "field_atol must be finite and non-negative" => () -> ions(; field_atol = -1.0),
        "field tolerances require rtol<1" => () -> ions(; field_rtol = 1.0),
        "and a positive tolerance" => () -> ions(; field_rtol = 0.0),
        "require exact neutrality" => () -> slab(markers(1); permittivity = 0.25),
        "positive net gyrocentre charge" => () -> slab(markers(-1); Te = 2.0),
        "must be positive normal values" => () -> ions(; B0 = 1e200),
        # chi is normal here, but not its product with the smallest squared wavenumber.
        "field symbols must be positive finite normal values" =>
            () -> ions(; lengths = (3e4, 5.0, 4.0), B0 = 1e151),
        "radius must be finite and positive" => pointlike,
        "mirror_amplitude must be nonnegative" => () -> ions(; mirror_amplitude = -0.5),
        "must survive grid conversion" => () -> ions(; mirror_amplitude = big"1e-400"),
        "require x and y entries" => () -> ions(; mirror_modes = (1,)),
        "mode must be a positive integer" => () -> ions(; mirror_modes = (0, 1)),
        "phase turns must be finite" => () -> ions(; mirror_phase_turns = (0, Inf)),
        "requires mode and phase_turns" => () -> neutral(; mirror_x_shear = (mode = 1,)),
        "requires positive mirror_y_amplitude" =>
            () -> neutral(; SHEAR..., mirror_y_amplitude = 0.0),
        "must be :finite_larmor or" => () -> neutral(; electromagnetic_gyroaverage = :no),
        "zero-Larmor gyroaverage requires" =>
            () -> neutral(; electromagnetic_gyroaverage = :zero_larmor),
        "must be :equal or :weighted" => () -> ions(; pair_collision_weighting = :no),
        "gyrocentre pair law must be" => () -> ions(; pair_collision_law = :no),
        "active pair channels require" => () -> neutral(; CHANNEL...),
        "mirror thermal pairs require" =>
            () -> ions(; GUIDE..., pair_collision_law = :mirror_thermal),
        "parallel ring exchange requires" => () -> neutral(; RING..., RATE...),
        "same-population pairs" => () -> neutral(; MAGNETIC..., RING..., RATE..., CROSS...),
        "weighted gyrocentre pairs require" => () -> ions(; WEIGHTED...),
        "interspecies gyrocentre pairs require" => () -> ions(; CROSS...),
        "same-population laws cannot be combined" => () -> ions(; RATE..., WEIGHTED..., CROSS...),
        "single gyrocentre collision policy" => () -> ions(; RATE..., pitch_collision_rate = 1.0),
        "electromagnetic pairs require" => () -> neutral(; MAGNETIC..., RATE...),
        "pitch collision rate must be finite" => () -> ions(; pitch_collision_rate = -1.0),
        "must survive grid conversion" => () -> ions(; pitch_collision_rate = big"1e-400"),
        "requires a positive pitch rate" => () -> ions(; collision_rng = Xoshiro(1)),
        "requires an explicit Xoshiro" => () -> ions(; pitch_collision_rate = 1.0),
        "electromagnetic slab requires" => () -> neutral(; MAGNETIC..., GUIDE...),
        "gyrokinetic polarization must be" => () -> ions(; polarization = :no),
        "requires a uniform electrostatic slab" => () -> neutral(; GUIDE..., FLR...),
        "one reference temperature per population" => () -> neutral(; FLR...),
        "must be real energies" => () -> neutral(; FLR..., polarization_temperatures = (1.0, true)),
        "requires polarization=:maxwellian_flr" =>
            () -> neutral(; polarization_temperatures = (1.0, 1.0)),
        "free energy requires an electromagnetic slab" =>
            () -> neutral(; electromagnetic_free_energy = (;)),
        "weight bath requires a uniform" => () -> neutral(; weight_bath = ()),
    )
end

@testset "The first field solve refuses what it cannot represent" begin
    # Cold electrons copy the ion density, which almost vanishes far from a single node. The
    # mean over y and z does not take part, and it exceeds the mean density there.
    species = markers(1)
    foreach(p -> foreach(a -> fill!(a, 0), (p.X..., p.mu)), species)
    st = slab(species; Te = 1e-3)
    @test_throws "electron density must remain finite and strictly positive" init!(st)
    st = neutral(; LOCAL..., field_rtol = 1e-30)
    @test_throws "failed its fresh original tensor residual" init!(st)
    # A tolerance above all charge densities accepts a potential of zero.
    st = init!(neutral(; LOCAL..., field_atol = floatmax()))
    @test all(iszero, st.phi) && st.last_report.residual > 0
    # In an extremely long box, the smallest eigenvalue vanishes beside the largest one.
    species = markers(-1)
    species[2].X[3] .= 2e9
    st = slab(species; permittivity = 0.25, lengths = (3.0, 4.0, 6e9), LOCAL...)
    @test_throws "local polarization solve failed" init!(st)
end

@testset "The field and the motion refuse numbers beyond the range of Float64" begin
    # All ions and electrons have one weight. A tracer without weight follows their field.
    function extreme(weight; tracer = (1, 1), options...)
        species = [markers(-1); GyrocentreSet{Float64}(1; q = tracer[1], m = tracer[2])]
        foreach((p, w) -> fill!(p.weight, w), species, (weight, weight, 0))
        return init!(slab(species; options...))
    end
    advance!(st) = step!(st, st.owners, 0.25)
    # The potential is about 1e306 here, but the box is so flat that its slope is 1e310.
    flat = (; permittivity = 1e-12, B0 = 1e153, lengths = (3.0, 4.0, 2.0^-12))
    check_inputs(
        "division lost a nonzero component" => () -> extreme(1e-150; permittivity = 1e200),
        "potential is not representable" => () -> extreme(1e300; permittivity = 1e-20),
        "sample/gradient is not representable" => () -> advance!(extreme(1e300; flat...)),
        "characteristic rate is not representable" =>
            () -> advance!(extreme(1.0; tracer = (1e200, 1e-200), permittivity = 1.0)),
    )
end

@testset "A step refuses a model that was changed from outside" begin
    plane, tensor = (; mirror_amplitude = 0.5), LOCAL
    for (message, build, options, change) in (
        ("workspace is already in use", ions, (;), st -> st.busy[] = true),
        ("clock/completed interval disagree", ions, (;), st -> st.last_dt = 1),
        ("requires its field receipt", ions, (;), st -> st.last_report = nothing),
        ("boundary fields must be finite", ions, (;), st -> st.phi[1] = NaN),
        ("must be periodic representatives", ions, (;), st -> st.owners[1].X[1][1] = 3),
        ("fixed charges/masses/mu/weights", ions, (;), st -> st.owners[1].mu[1] += 1),
        ("fixed charges/masses/mu/weights", ions, (;), st -> st.owners[1].weight[1] += 1),
        ("particle count changed", ions, (;), st -> foreach(pop!, H._sg_arrays(st.owners[1]))),
        ("Fourier metadata changed", ions, (;), st -> st.g.kfull[1][2] *= 2),
        ("fixed inventory geometry changed", ions, (;), st -> pop!(st._counts)),
        ("fixed quadrature geometry changed", ions, (;), st -> pop!(st._phases)),
        ("invariant/radius geometry changed", ions, (;), st -> pop!(st._mu[1])),
        ("stage population count changed", ions, (;), st -> pop!(st.work.old)),
        ("stage component geometry changed", ions, (;), st -> pop!(st.work.old[1].vpar)),
        ("mirror ring cache must match", ions, plane, st -> pop!(st.mirror.rings[1])),
        ("coefficients changed", ions, tensor, st -> pop!(st.polarization.rows)),
        ("workspace layout changed", ions, tensor, st -> pop!(st.polarization.rhs)),
        ("electromagnetic field/work", neutral, MAGNETIC, st -> pop!(st.electromagnetic.rhs)),
        ("marker workspace changed", neutral, MAGNETIC, st -> pop!(st.electromagnetic.rows[1])),
        ("canonical phase", neutral, MAGNETIC, st -> st.electromagnetic.apar[1] = NaN),
    )
        st = init!(build(; options...))
        change(st)
        before = contents(st)
        @test_throws message step!(st, st.owners, 0.25)
        @test isempty(differences(contents(st), before))
    end
    st = init!(ions())
    shifted = view([st.owners; st.owners], Base.IdentityUnitRange(3:4))
    # The electromagnetic diagnostics repeat the receipts of the last step.
    function altered(name, entry)
        em = init!(neutral(; MAGNETIC...))
        receipt = getfield(em.electromagnetic, name)
        receipt[] = merge(receipt[], NamedTuple{(entry,)}((big(1) // 1,)))
        return em
    end
    unused = ions()
    check_inputs(
        "invalid synchronous gyrokinetic phase" => () -> step!(unused, unused.owners, 0.25),
        "must be an ordered vector" => () -> slab_gyrokinetic_diagnostics(st, Tuple(st.owners)),
        "offset arrays are not supported" => () -> slab_gyrokinetic_diagnostics(st, shifted),
        "population count changed" => () -> slab_gyrokinetic_diagnostics(st, st.owners[1:1]),
        "identity/order changed" => () -> slab_gyrokinetic_diagnostics(st, reverse(st.owners)),
        "differs from its Ampère receipt" =>
            () -> slab_gyrokinetic_diagnostics(altered(:report, :gauge)),
        "energy differs from its receipt" =>
            () -> slab_gyrokinetic_diagnostics(altered(:energy, :after)),
    )
end

@testset "Each electromagnetic marker owns its complete ring stencil" begin
    for initialized in (false, true), field in (:nodes, :weights, :gradients)
        st = neutral(; MAGNETIC...)
        initialized && init!(st)
        em = st.electromagnetic
        source, target = em.rows[1][1], em.rows[2][2]
        part(name) = getfield(name === field ? source : target, name)
        em.rows[2][2] = H._SlabEMRingRow(part(:nodes), part(:weights), part(:gradients))
        state() = contents(
            st.owners,
            st.rho_gc,
            st.phi,
            st.initialized,
            st.step,
            em.rows,
            em.apar,
            em.canonical,
        )
        before = state()
        if initialized
            @test_throws "roles must be independent" step!(st, st.owners, 0.25)
            @test_throws "roles must be independent" slab_gyrokinetic_diagnostics(st)
        end
        @test_throws "roles must be independent" init!(st)
        @test isempty(differences(state(), before))
        em.rows[2][2] = target
        @test step!(init!(st), st.owners, 0.25) === st
    end
end

@testset "A refused step leaves the model as it was, and so does an empty one" begin
    st = init!(ions())
    step!(st, st.owners, 0.25)
    for (message, dt) in (
        "must be nonnegative" => -0.25,
        "nonzero inputs must survive conversion" => big"1e-400",
        "does not advance the clock" => 1e-300,
        # The first stage gives a velocity whose displacement overflows in the next one.
        "RK stage is not representable" => 1e300,
    )
        check_rejected(() -> step!(st, st.owners, dt), message, st)
    end
    small(model) = without_subnormals(() -> step!(model, model.owners, 0.25))
    check_rejected(() -> small(st), "slab gyrokinetics requires nearest rounding", st)
    guided = init!(neutral(; GUIDE...))
    for model in (st, guided)
        before = saved_state(model)
        @test step!(model, model.owners, 0) === model
        @test isempty(differences(saved_state(model), before))
    end
    # A vector guide admits a marker only while its effective field points forward.
    guided.owners[1].vpar[1] = -100
    before = contents(guided)
    @test_throws "B* parallel must be strictly positive" step!(guided, guided.owners, 0)
    @test isempty(differences(contents(guided), before))
end

# A saved state with a changed entry of its field receipt or of its electromagnetic part.
function receipt(s; changes...)
    names = fieldnames(SlabGyrokineticFieldReport)
    values = [get(changes, name, getfield(s.last_report, name)) for name in names]
    return (; s..., last_report = SlabGyrokineticFieldReport{Float64}(values...))
end
function magnetic(s, part, entry)
    changed = merge(s.electromagnetic[part], NamedTuple{(entry,)}((big(-1) // 1,)))
    fields = merge(s.electromagnetic, NamedTuple{(part,)}((changed,)))
    return (; s..., electromagnetic = fields)
end
# Both saved populations hold the same array of velocities.
function shared(s)
    vpar = s.populations[1].vpar
    return (; s..., populations = [(; p..., vpar) for p in s.populations])
end

@testset "Finite edits cannot replace a synchronized slab boundary" begin
    for (message, options, change!) in (
        ("clock/completed interval disagree", (;), st -> st.time += 1),
        ("clock or field receipt changed", (;), st -> st.step += 1),
        (
            "motion changed without init!",
            (;),
            st -> st.owners[1].X[1][1] = nextfloat(st.owners[1].X[1][1]),
        ),
        ("motion changed without init!", MAGNETIC, st -> st.owners[1].vpar[1] += 1),
        ("fields changed without init!", (;), st -> st.rho_gc[1] += 1),
        ("fields changed without init!", LOCAL, st -> st.phi[1] += 1),
        ("canonical phase changed", MAGNETIC, st -> st.electromagnetic.apar[1] += 1),
        ("canonical phase changed", MAGNETIC, st -> st.electromagnetic.canonical[1][1] += 1),
    )
        st = init!(neutral(; options...))
        step!(st, st.owners, 0.25)
        saved = H._checkpoint_state(st, st.owners)
        change!(st)
        damaged = contents(st)
        for call in (
            () -> step!(st, st.owners, 0),
            () -> step!(st, st.owners, 0.125),
            () -> slab_gyrokinetic_diagnostics(st),
            () -> H._checkpoint_state(st, st.owners),
        )
            @test_throws message call()
            @test isempty(differences(contents(st), damaged))
        end
        H._restore_checkpoint_state!(st, st.owners, saved)
        step!(st, st.owners, 0.125)
        @test slab_gyrokinetic_diagnostics(st).time == 0.375
    end
    st = init!(ions())
    st.owners[1].vpar[1] += 1
    init!(st)
    @test step!(st, st.owners, 0) === st
    @test iszero(slab_gyrokinetic_diagnostics(st).step)
end

@testset "The last slab interval must advance a represented clock" begin
    for T in (Float32, Float64)
        unit, tiny = one(T), nextfloat(zero(T))
        half = eps(T) / T(2)
        # Rounding can hide the earlier clock or put a half-spacing tie on
        # the even endpoint. The next odd endpoint cannot win the same tie.
        other = T === Float32 ? Float64 : Float32
        @test !H._step_clock_interval(unit, 1, one(other))
        @test !H._step_clock_interval(zero(T), 0, zero(other))
        @test H._step_clock_interval(unit, 2, unit)
        @test H._step_clock_interval(unit, 2, half / T(2))
        @test !H._step_clock_interval(nextfloat(unit), 2, half)
        @test H._step_clock_interval(nextfloat(unit), 2, nextfloat(half))
        @test H._step_clock_interval(4tiny, 4, tiny)
        @test !H._step_clock_interval(4tiny, 4, 2tiny)
    end
    st = init!(ions())
    for _ = 1:2
        step!(st, st.owners, 0.25)
    end
    saved = H._checkpoint_state(st, st.owners)
    damaged = (; saved..., last_dt = nextfloat(0.0))
    check_rejected(
        () -> H._restore_checkpoint_state!(st, st.owners, damaged),
        "clock/completed interval disagree",
        st,
    )
    @test H._restore_checkpoint_state!(st, st.owners, saved) === st
end

@testset "A restart repeats the run, and a damaged checkpoint changes nothing" begin
    check_restart(
        () -> init!(ions()),
        st -> step!(st, st.owners, 0.25);
        refused = [
            "fields/schema do not match" => s -> (; s..., extra = 1),
            "unsupported gyrokinetic checkpoint" => s -> (; s..., schema = 2),
            "field policy differs" =>
                s -> (; s..., configuration = (; s.configuration..., nring = 4)),
            "clock/receipt types differ" => s -> (; s..., time = 0.25f0),
            "clock/completed interval disagree" => s -> (; s..., last_dt = 0.5),
            "clock/completed interval disagree" => s -> (; s..., last_dt = 0.0),
            "clock/completed interval disagree" => s -> (; s..., last_dt = 0.125),
            "receipt contains NaN" => s -> receipt(s; residual = NaN),
            "receipt norm is negative" => s -> receipt(s; gauge = -1.0),
            "range flag disagrees" => s -> receipt(s; range_resolved = false),
            "exceeds its field or gauge tolerance" =>
                s -> receipt(s; residual = nextfloat(s.last_report.tolerance)),
            "exceeds its field or gauge tolerance" =>
                s -> receipt(s; gauge = nextfloat(s.last_report.gauge_tolerance)),
            "nodal charge or electron response" =>
                s -> receipt(s; charge_defect = nextfloat(s.last_report.charge_defect)),
            "nodal charge or electron response" =>
                s -> receipt(
                    s;
                    electron_response_amplitude = nextfloat(
                        s.last_report.electron_response_amplitude,
                    ),
                ),
            "ordered population count differs" => s -> (pop!(s.populations); s),
            "population storage/precision differs" =>
                s -> (; s..., populations = [(; p..., q = Float32(p.q)) for p in s.populations]),
            "population inventory/mu differs" => s -> (s.populations[1].mu[1] += 1; s),
            "fixed marker weights differ" => s -> (s.populations[1].weight[1] += 1; s),
            "published periodic representatives" => s -> (s.populations[1].X[1][1] = 3; s),
            "fields must be finite" => s -> (s.phi[1] = NaN; s),
            "incoming physical/configuration roles" => s -> (; s..., phi = s.rho_gc),
            "incoming physical/configuration roles" => shared,
            "saved density differs" => s -> (s.rho_gc[1] += 1; s),
            "fresh modal field residual" => s -> (s.phi[1] += 1; s),
            "zero-mean gauge gate" => s -> (s.phi .+= 1; s),
        ],
    )
end

@testset "The other field models restart exactly and refuse damaged checkpoints" begin
    amplitude = "cannot contain an adiabatic response"
    for (options, cases) in (
        LOCAL => (
            amplitude => s -> receipt(s; electron_response_amplitude = 1.0),
            "local field receipt differs" => s -> receipt(s; residual = 0.0),
            "fresh original tensor residual" => s -> (s.phi[1] += 1; s),
        ),
        SHEAR => ("local field receipt differs" => s -> receipt(s; residual = 0.0),),
        MAGNETIC => (
            "storage or receipt differs" => s -> (s.electromagnetic.apar[1] = NaN; s),
            "plane-mean gauge gate" => s -> (s.electromagnetic.apar .+= 1; s),
            "original kinetic Ampère row" => s -> (s.electromagnetic.apar[1:2] .+= (1, -1); s),
            "mechanical velocities differ" => s -> (s.populations[1].vpar[1] += 1; s),
            "current receipt differs" => s -> magnetic(s, :ampere, :gauge),
            "electromagnetic energy phase differs" => s -> magnetic(s, :energy, :initial),
        ),
    )
        st, twin = init!(neutral(; options...)), neutral(; options...)
        step!(st, st.owners, 0.25)
        H._restore_checkpoint_state!(twin, twin.owners, H._checkpoint_state(st, st.owners))
        @test isempty(differences(saved_state(twin), saved_state(st)))
        foreach(model -> step!(model, model.owners, 0.25), (st, twin))
        @test isempty(differences(saved_state(twin), saved_state(st)))
        for (message, change) in cases
            state = change(H._checkpoint_state(st, st.owners))
            check_rejected(() -> H._restore_checkpoint_state!(st, st.owners, state), message, st)
        end
        # Loading also needs a state that shares no array with the live model.
        live = (; H._checkpoint_state(st, st.owners)..., phi = st.phi)
        message = "must be detached from live"
        check_rejected(() -> H._restore_checkpoint_state!(st, st.owners, live), message, st)
    end
end

# Copies of the options in which one number, one order or the weighting is another one. The
# channels sort their populations.
variants(x::Union{Real,Vector}) = [2x]
variants(x::Tuple{Int,Int}) = [reverse(x)]
variants(x::Tuple) = [Base.setindex(x, v, i) for i in eachindex(x) for v in variants(x[i])]
variants(x::NamedTuple) =
    [(; x..., name => v) for name in keys(x) if name !== :populations for v in variants(x[name])]
variants(x) = x === :equal ? [:weighted] : []

@testset "A checkpoint belongs to one set of parameters" begin
    collision_rng, tolerances = Xoshiro(1), (; field_rtol = 1e-8, field_atol = 1e-8)
    box = (; cells = (3, 3, 3), lengths = (3.0, 4.0, 5.0), B0 = 1.0)
    harmonics = (; mirror_modes = (1, 2), mirror_phase_turns = (0.25, 0.125))
    thermal = (; mirror_amplitude = 0.5, pair_collision_law = :mirror_thermal)
    coupled = (; ampere_atol = 1e-8, pair_collision_law = :coupled_ring_parallel)
    equal = (; pair_collision_weighting = :equal)
    reference = (
        temperatures = (8.0, 4.0),
        drifts = (0.5, 1.0),
        parallel_edges = (0.5, 1.5),
        moment_edges = (0.5, 1.5),
    )
    row = (rate = 1.0, temperature = 1.0, drift = 1.0, quantum = 0.5, phase_volumes = ones(2))
    for (charge, options) in (
        1 => (; Te = 2.0, e = 0.5, nring = 3, box..., tolerances...),
        1 => (; Te = 2.0, GUIDE..., harmonics...),
        1 => (; Te = 2.0, pitch_collision_rate = 1.0, collision_rng),
        -0.5 => (; Te = 2.0),
        -1 => SHEAR,
        -1 => (; FLR..., polarization_temperatures = (1.0, 2.0)),
        -1 => (; LOCAL..., weight_bath = (row, nothing)),
        -1 => (; thermal..., RATE..., CROSS..., collision_rng),
        -1 => (; thermal..., RATE..., equal..., collision_rng),
        -1 => (; MAGNETIC..., coupled..., RATE..., CHANNEL..., equal..., collision_rng),
        -1 => (; MAGNETIC..., electromagnetic_free_energy = reference),
    )
        charge == -1 && (options = (; permittivity = 0.25, options...))
        saved(options) = contents(H._sg_configuration(slab(markers(charge); options...)))
        original = saved(options)
        @test isempty(filter(changed -> saved(changed) == original, variants(options)))
    end
end

@testset "The archive names the units of the model" begin
    mktempdir() do directory
        for (st, unit) in (
            ions() => "Te energy",
            neutral() => "vacuum permittivity",
            neutral(; MAGNETIC...) => "vacuum permittivity and permeability",
        )
            path = archive_run(joinpath(directory, unit), init!(st); rng_seed = 1)
            normalization = "coherent SI-form slab gyrokinetic ($unit)"
            @test load_archive(path).meta.normalization == normalization
        end
    end
end
