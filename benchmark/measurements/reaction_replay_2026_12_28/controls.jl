using Random, LinearAlgebra, Test, FFTW, Serialization
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
using HybridPlasmaPIC
include(joinpath(pwd(), "test", "integrators", "support", "ionizing.jl"))
include(joinpath(pwd(), "test", "support", "TestSupport.jl"))
@show VERSION Threads.nthreads() BLAS.get_num_threads()
@assert only(ARGS) in ("original", "fixed")
original = only(ARGS) == "original"
@show original
using .TestSupport
function getcase(T, source, shape = CIC(); incoming = T(1))
    g = FourierGrid((4,), (T(1),))
    ps = together(g, [(0.125,)]; speed = 0)
    drift = source in (:moving, :streams, :tabstream) ? T(-0.25) : T(0)
    velocity = (T(0), drift, T(0))
    tail =
        source in (:streams, :tabstream) ?
        (neutral_streams = ((fraction = 1, velocity = velocity),),) : (neutral_velocity = velocity,)
    law = source in (:table, :tabstream) ? table((0, 4), (CERTAIN, CERTAIN), :zero) : CERTAIN
    ps[1].v[2][1] = incoming
    return started(g, ps; shape, neutral_inventory = 1, cross_section = law, E_iz = 1 // 8, tail...)
end
function saved_model_equal(run, record)
    return isempty(differences(contents(H._checkpoint_state(run...)), contents(record)))
end
function load_both(fresh, state, bad, original)
    model = fresh()
    mktempdir() do tmp
        file = joinpath(tmp, "state.bin")
        H._restore_checkpoint_state!(model..., state)
        archive_run(file, model...; rng_seed = 3)
        meta = load_archive(file).meta
        for edit in bad, raw in (false, true)
            dest = fresh()
            old = saved_state(dest...)
            raw ? serialize(file, edit) : H.save_run(file, edit, meta)
            load! = raw ? load_checkpoint! : load_archive!
            if original
                load!(dest..., file)
                @test saved_model_equal(dest, edit)
            else
                @test_throws ArgumentError load!(dest..., file)
                @test isempty(differences(saved_state(dest...), old))
            end
        end
        record = H._checkpoint_state(model...)
        a, b = fresh(), fresh()
        save_checkpoint(file, model...)
        load_checkpoint!(a..., file)
        @test saved_model_equal(a, record)
        archive_run(file, model...; rng_seed = 3)
        load_archive!(b..., file)
        @test saved_model_equal(b, record)
        for r in (model, a, b)
            step!(r..., 0.03125)
        end
        @test saved_model_equal(a, H._checkpoint_state(model...))
        @test saved_model_equal(b, H._checkpoint_state(model...))
    end
end
function latestchecks(T, source, original)
    fresh = () -> getcase(T, source)
    model = fresh()
    step!(model..., T(0.125))
    r = electrostatic_diagnostics(model...)
    @test r.last_ionization.events == 1
    @test model[2][1].id == UInt64[1, 3] && model[2][2].id == UInt64[2, 4] && r.nextid == 5
    @test all(iszero, model[1].inner.ne)
    @test r.last_ionization.field_rounding == 0 && r.neutral_remaining == 0
    @test iszero(sum(Q(ps.q) * sum(Q, ps.weight) for ps in model[2]))
    before = source in (:moving, :streams, :tabstream) ? Q(5 // 4) : Q(1)
    after = Q(model[2][1].v[2][1]) + before - 1
    @test r.last_ionization.kinetic_loss == (before^2 - after^2) / 2
    @test r.last_ionization.recoil == (Q(0), before - after, Q(0))
    s = H._checkpoint_state(model...)
    changed(last) = merge(s, (last = last, total = last))
    absent = merge(s.last, (kinetic_loss = Q(0), recoil = (Q(0), Q(0), Q(0))))
    edits = Any[
        changed(merge(s.last, (field_rounding = Q(-1),))),
        changed(merge(s.last, (kinetic_loss = s.last.kinetic_loss + Q(1 // 32),))),
    ]
    if haskey(s, :last_bath_work)
        push!(edits, merge(changed(absent), (last_bath_work = Q(0), bath_work = Q(0))))
    else
        push!(edits, changed(absent))
    end
    load_both(fresh, s, edits, original)
end
function changed_charge(original)
    fresh() = begin
        ps = together(UNIT, [(1 / 8,)]; speed = 0)
        ps[1].v[1][1] = 1.1
        started(UNIT, ps; neutral_inventory = 2, cross_section = CERTAIN, E_iz = 1 / 8)
    end
    run = fresh()
    step!(run..., 1 / 16)
    s = H._checkpoint_state(run...)
    @test s.last.events == 1 && !iszero(s.last.field_rounding)
    r = merge(s.last, (field_rounding = Q(-1),))
    load_both(fresh, s, [merge(s, (last = r, total = r))], original)
end
function lawwitness(T, original)
    source = getcase(T, :table)
    step!(source..., T(0.125))
    s = H._checkpoint_state(source...)
    for kind in (:threshold, :zero_area)
        ps = together(source[1].inner.g, [(0.125,)]; speed = 0)
        ps[1].v[2][1] = 1
        loss = kind == :threshold ? T(1 / 2) : T(1 / 8)
        law = kind == :threshold ? s.cross_section : table((0, 1 / 4), (CERTAIN, CERTAIN), :zero)
        target =
            started(source[1].inner.g, ps; neutral_inventory = 1, cross_section = law, E_iz = loss)
        r = merge(s.last, (binding = Q(loss),))
        cfg = H._checkpoint_state(target...)
        edit = merge(s, (cross_section = cfg.cross_section, E_iz = loss, last = r, total = r))
        pre = saved_state(target...)
        if original
            H._restore_checkpoint_state!(target..., edit)
            @test saved_model_equal(target, edit)
        else
            @test_throws "matching ordered primary" H._restore_checkpoint_state!(target..., edit)
            @test isempty(differences(saved_state(target...), pre))
        end
    end
end
function checkthresholds(T, shape)
    for v in (prevfloat(T(0.5)), T(0.5), nextfloat(T(0.5)))
        run = getcase(T, :cold, shape; incoming = v)
        step!(run..., T(1 / 16))
        expected = Q(v)^2 / 2 > Q(1 // 8)
        s = H._checkpoint_state(run...)
        @test s.last.events == Int(expected)
        @test (s.rng == Xoshiro(3)) == !expected
        @test s.nextid == 3 + 2 * Int(expected)
        @test s.last.binding == Int(expected) * Q(1 // 8)
        H._restore_checkpoint_state!(run..., s)
        @test saved_model_equal(run, s)
    end
    g = FourierGrid((4,), (T(1),))
    ps = together(g, [(0.125,)]; speed = 0)
    ps[1].id[1] = typemax(UInt64) - 2
    ps[1].v[2][1] = 1
    st, ps = started(g, ps; shape, neutral_inventory = 1, cross_section = CERTAIN, E_iz = 1 / 8)
    old = saved_state(st, ps)
    @test_throws ArgumentError step!(st, ps, T(0.125))
    @test isempty(differences(saved_state(st, ps), old))
end
function checkdrift(original)
    T = Float32
    g = FourierGrid((4,), (T(1),))
    pair = [ParticleSet{1,T}(0; q, m = T(2)^56) for q in (-1, 1)]
    tiny = 2.0^-151
    opts = (pair_rate = 1, pair_capacity = 1, pair_weight = T(2)^95)
    for id_namespace in (:shared, :per_species)
        for v in (tiny, -tiny)
            new() =
                PairedEMPICStepper(g, deepcopy(pair); id_namespace, opts..., velocity = (0, v, 0))
            if original
                run = new()
                step!(init!(run), 1)
                @test run.velocity == (0.0f0, 0.0f0, 0.0f0)
                @test electromagnetic_diagnostics(run).source.transfer.momentum[2] == 0
            else
                @test_throws "nonzero source velocity" new()
            end
        end
        represented = 2.0^-149
        st = PairedEMPICStepper(
            g,
            deepcopy(pair);
            id_namespace,
            opts...,
            velocity = (-0.0, represented, 0),
        )
        @test isequal(st.velocity, (-0.0f0, nextfloat(0.0f0), 0.0f0))
        step!(init!(st), 1)
        @test electromagnetic_diagnostics(st).source.transfer.momentum[2] == 8
        @test all(iszero, st.inner.rho_np1)
        @test st.species[1].id == UInt64[1] &&
              st.species[2].id == UInt64[(id_namespace == :shared ? 2 : 1)]
    end
end
@testset "P36 checkpoints, controls and rollback" begin
    for T in (Float32, Float64)
        lawwitness(T, original)
        for source in (:cold, :moving, :streams, :table, :tabstream)
            latestchecks(T, source, original)
        end
        for shape in (NGP(), CIC(), TSC(), PCS())
            checkthresholds(T, shape)
        end
    end
    checkdrift(original)
    changed_charge(original)
end
