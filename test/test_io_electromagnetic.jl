using HybridPlasmaPIC, Test, Serialization

# EM checkpoint capture and restore are generic in T and D, so fixtures use Float64.
function io_em_run(State, ::Val{D}; shape = CIC(), mobile = false, relativistic = false) where {D}
    T = Float64
    g = FourierGrid(ntuple(_ -> 4, D), ntuple(_ -> T(2π), D))
    function population(count, charge, mass)
        counts = ntuple(_ -> count, D)
        ps = ParticleSet{D,T}(prod(counts); q = charge, m = mass)
        load_lattice!(ps, ntuple(_ -> zero(T), D), g.L, counts)
        set_density_weight!(ps, T(0.7), g)
        ps.weight .*= one(T) .+ T(0.01) .* cos.(ps.x[1])
        for c = 1:3
            ps.v[c] .= T(0.01c) .* cos.(ps.x[1])
        end
        return ps
    end
    electrons = population(2, -one(T), one(T))
    ions = mobile ? population(3, one(T), T(16)) : nothing
    settings = (; n0 = T(0.7), c = T(3), mi = T(16), shape, mobile, relativistic, n_sub = 2)
    st = State(g, nparticles(electrons); settings...)
    Ey, Bz = st isa EMPIC1D ? (st.Ey, st.Bz) : (st.E[2], st.B[3])
    for I in CartesianIndices(g.n)
        x = T(I[1] - 1) * g.dx[1]
        Ey[I], Bz[I] = T(0.01) * sin(x), T(0.02) * cos(x)
    end
    init_empic!(st, electrons, ions)
    return st, electrons, ions
end

function io_em_serialized(value)
    io = IOBuffer()
    serialize(io, value)
    return take!(io)
end

io_em_particle_values(ps) =
    ps === nothing ? nothing : (ps.x, ps.v, ps.weight, ps.id, ps.tag, ps.q, ps.m)
io_em_fields(st::EMPIC1D) = (st.Ex, st.Ey, st.Bz, st.Jx, st.Jy, st.rho_n, st.rho_np1)
io_em_fields(st::EMPIC) = (st.E, st.B, st.J, st.rho_n, st.rho_np1)
io_em_arrays(ps) = (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)

# Read the solver directly so omission from checkpoint capture cannot make
# the restart comparison pass merely by omitting the same state on both sides.
function io_em_bytes(st, electrons, ions = nothing)
    names = (:n0, :c, :shape, :relativistic, :mobile, :mi, :n_sub)
    settings = (typeof(st), st.g.n, st.g.L, map(name -> getproperty(st, name), names))
    clock = (st.time[], st.step[], st.last_dt[], st.last_sub_dt[])
    particles = map(io_em_particle_values, (electrons, ions))
    return io_em_serialized((settings, particles, io_em_fields(st), clock))
end

function io_em_workspaces(st::EMPIC1D)
    return (
        map(length, (st.Exp, st.Eyp, st.Bzp, st.work)),
        map(length, (st.Exi, st.Eyi, st.Bzi, st.worki)),
    )
end

function io_em_workspaces(st::EMPIC)
    return (
        map(length, (st.Ep..., st.Bp..., st.mide..., st.worke)),
        map(length, (st.Epi..., st.Bpi..., st.midi..., st.worki)),
    )
end

function io_em_reject_unchanged(st, electrons, ions, path)
    before = io_em_bytes(st, electrons, ions)
    workspaces = io_em_workspaces(st)
    @test_throws ArgumentError load_checkpoint!(st, electrons, ions, path)
    @test io_em_bytes(st, electrons, ions) == before
    @test io_em_workspaces(st) == workspaces
end

# Failed checkpoint and archive captures leave the existing file untouched.
function io_em_reject_capture(path, st, populations...)
    bytes = read(path)
    @test_throws ArgumentError save_checkpoint(path, st, populations...)
    @test read(path) == bytes
    @test_throws ArgumentError archive_run(path, st, populations...; rng_seed = 3)
    @test read(path) == bytes
end

function io_em_views(ps::ParticleSet{D,T}; short = false) where {D,T}
    part(a) = view(a, short ? (1:1) : Colon())
    return ParticleSet{D,T}(
        map(part, ps.x),
        map(part, ps.v),
        part(ps.weight),
        part(ps.id),
        part(ps.tag),
        ps.q,
        ps.m,
    )
end

@testset "EM checkpoint preserves species, diagnostics, configuration and phase" begin
    # Each phase pairs with one shape and relativistic alternates against ion
    # mobility, so every setting and phase is restored at least once.
    for (State, D) in ((EMPIC1D, 1), (EMPIC, 1), (EMPIC, 3)),
        mobile in (false, true),
        (scenario, shape) in ((:initial, NGP()), (:live, CIC()), (:reset, TSC()))

        relativistic = mobile ⊻ (scenario === :live)
        st, electrons, ions = io_em_run(State, Val(D); shape, mobile, relativistic)
        if scenario != :initial
            step_empic!(st, electrons, ions, 0.008)
            st.n_sub = 3
            step_empic!(st, electrons, ions, 0.005)
        end
        scenario == :reset && init_empic!(st, electrons, ions)
        # A setting changed between steps must not rewrite the saved fast half level.
        st.n_sub = 5
        mktempdir() do dir
            path = joinpath(dir, "checkpoint.bin")
            @test save_checkpoint(path, st, electrons, ions) == path
            restored = State(
                FourierGrid(st.g.n, st.g.L),
                1;
                n0 = 0.2,
                c = 5.0,
                mi = 25.0,
                shape = typeof(shape)(),
                mobile,
                relativistic = !relativistic,
            )
            e2 = ParticleSet{D,Float64}(1; q = -1.0)
            i2 = mobile ? ParticleSet{D,Float64}(1; q = 1.0, m = 25.0) : nothing
            @test load_checkpoint!(restored, e2, i2, path) === restored
            @test io_em_bytes(restored, e2, i2) == io_em_bytes(st, electrons, ions)
            @test all(==(nparticles(electrons)), io_em_workspaces(restored)[1])
            @test all(==(mobile ? nparticles(ions) : 0), io_em_workspaces(restored)[2])
            @test em_field_energy(restored) === em_field_energy(st)
            diagnostic_dt = st.step[] == 0 ? 0.001 : st.last_sub_dt[]
            @test charge_conservation_residual(restored, diagnostic_dt) ===
                  charge_conservation_residual(st, diagnostic_dt)
            if scenario == :live
                archive = joinpath(dir, "archive.bin")
                @test archive_run(archive, st, electrons, ions; rng_seed = 19) == archive
                archived = load_archive(archive)
                @test io_em_serialized(archived.state) == io_em_serialized(deserialize(path))
                @test archived.meta.rng_seed == 19
            end
            # Includes a zero-length step and n_sub changes after restart.
            for (dt, ns) in ((0.007, 5), (0.0, 4), (0.009, 4))
                st.n_sub = restored.n_sub = ns
                step_empic!(st, electrons, ions, dt)
                step_empic!(restored, e2, i2, dt)
                @test io_em_bytes(restored, e2, i2) == io_em_bytes(st, electrons, ions)
            end
        end
    end
end

@testset "EM checkpoint validates destinations and payloads before mutation" begin
    for State in (EMPIC1D, EMPIC)
        st, electrons, ions = io_em_run(State, Val(1); mobile = true, relativistic = true)
        step_empic!(st, electrons, ions, 0.01)
        mktemp() do path, io
            close(io)
            save_checkpoint(path, st, electrons, ions)
            saved = deserialize(path)
            # Solver type, mobility, shape, grid size, box, precision and dimension.
            Other = State === EMPIC1D ? EMPIC : EMPIC1D
            targets = (
                Other(st.g, 1; mobile = true, mi = 16.0),
                State(st.g, 1; mobile = false, mi = 16.0),
                State(st.g, 1; mobile = true, mi = 16.0, shape = TSC()),
                State(FourierGrid((8,), st.g.L), 1; mobile = true, mi = 16.0),
                State(FourierGrid(st.g.n, (4π,)), 1; mobile = true, mi = 16.0),
                State(FourierGrid(st.g.n, (Float32(2π),)), 1; mobile = true, mi = 16.0),
                EMPIC(FourierGrid((4, 4), (2π, 2π)), 1; mobile = true, mi = 16.0),
            )
            for target in targets
                D, T = length(target.g.n), typeof(target.n0)
                e2 = ParticleSet{D,T}(1; q = -one(T))
                i2 = target.mobile ? ParticleSet{D,T}(1; m = T(16)) : nothing
                foreach(a -> fill!(a, T(0.3)), e2.x)
                i2 === nothing || foreach(a -> fill!(a, T(0.7)), i2.x)
                io_em_reject_unchanged(target, e2, i2, path)
            end
            # Missing ions, wrong electron dimension and wrong ion precision.
            target, e2, i2 = io_em_run(State, Val(1); mobile = true)
            io_em_reject_unchanged(target, e2, nothing, path)
            io_em_reject_unchanged(target, ParticleSet{2,Float64}(1), i2, path)
            io_em_reject_unchanged(target, e2, ParticleSet{1,Float32}(1), path)
            before = io_em_bytes(target, e2, i2)
            @test_throws ArgumentError load_checkpoint!(target, e2, path)
            @test io_em_bytes(target, e2, i2) == before

            # Invalid ion storage is rejected before electron resizing or configuration.
            tiny = State(st.g, 1; mobile = true, mi = 25.0, n0 = 2.0, c = 6.0)
            tiny_e = ParticleSet{1,Float64}(1; q = -1.0)
            tiny_i = ParticleSet{1,Float64}(1; m = 25.0)
            tiny_e.x[1][1] = 0.3
            tiny_i.x[1][1] = 0.7
            io_em_reject_unchanged(tiny, tiny_e, io_em_views(i2; short = true), path)
            io_em_reject_unchanged(tiny, io_em_views(e2; short = true), i2, path)
            alias = ParticleSet{1,Float64}(1; m = 16.0)
            alias.x[1][1] = 0.7
            alias.weight = tiny_e.weight
            io_em_reject_unchanged(tiny, tiny_e, alias, path)

            # One malformed payload per validation rule.
            field_name = first(keys(HybridPlasmaPIC._empic_checkpoint_fields(st)))
            bad_fields = merge(saved.fields, NamedTuple{(field_name,)}((zeros(Float32, 3),)))
            fast_ion = merge(
                saved.ions,
                (v = (fill(saved.c, length(saved.ions.weight)), saved.ions.v[2], saved.ions.v[3]),),
            )
            malformed = (
                merge(saved, (integrator = :unsupported,)),
                merge(saved, (n0 = -1.0,)),
                merge(saved, (c = 0.0,)),
                merge(saved, (c = 3.0f0,)),
                merge(saved, (mobile = 1,)),
                merge(saved, (relativistic = 1,)),
                merge(saved, (n_sub = 0,)),
                merge(saved, (time = NaN,)),
                merge(saved, (step = -1,)),
                merge(saved, (last_dt = 0.0,)),
                merge(saved, (last_sub_dt = 0.0,)),
                merge(saved, (last_sub_dt = 0.1,)),
                merge(saved, (last_sub_dt = 0.005f0,)),
                merge(saved, (ions = nothing,)),
                merge(saved, (ions = fast_ion,)),
                merge(saved, (electrons = merge(saved.electrons, (q = 1.0,)),)),
                merge(saved, (electrons = merge(saved.electrons, (m = 2.0,)),)),
                merge(saved, (ions = merge(saved.ions, (q = -1.0,)),)),
                merge(saved, (ions = merge(saved.ions, (m = 25.0,)),)),
                merge(saved, (ions = merge(saved.ions, (m = 16,)),)),
                merge(saved, (ions = merge(saved.ions, (weight = [1.0],)),)),
                merge(saved, (ions = merge(saved.ions, (tag = Float64.(saved.ions.tag),)),)),
                merge(saved, (fields = bad_fields,)),
                merge(saved, (fields = merge(saved.fields, (rho_np1 = zeros(3),)),)),
                (; (k => v for (k, v) in pairs(saved) if k != :last_sub_dt)...),
            )
            for bad in malformed
                serialize(path, bad)
                io_em_reject_unchanged(tiny, tiny_e, tiny_i, path)
            end

            # Externally edited fields are restored by name, here into independent views.
            for arrays in io_em_fields(st), a in (arrays isa Tuple ? arrays : (arrays,))
                a[1] += 0.125
            end
            save_checkpoint(path, st, electrons, ions)
            edited = deserialize(path)
            reordered = (;
                extra = :unused,
                (k => getproperty(edited.fields, k) for k in reverse(keys(edited.fields)))...,
            )
            serialize(path, merge(edited, (fields = reordered,)))
            for ps in (e2, i2), a in (ps.x..., ps.v..., ps.weight)
                fill!(a, 0.2)
            end
            ev, iv = io_em_views(e2), io_em_views(i2)
            @test load_checkpoint!(target, ev, iv, path) === target
            @test io_em_bytes(target, e2, i2) == io_em_bytes(st, electrons, ions)
            @test charge_conservation_residual(target, st.last_sub_dt[]) ===
                  charge_conservation_residual(st, st.last_sub_dt[])
            step_empic!(st, electrons, ions, 0.006)
            step_empic!(target, ev, iv, 0.006)
            @test io_em_bytes(target, e2, i2) == io_em_bytes(st, electrons, ions)

            # Missing ions and an ion mass that differs from mi fail at capture.
            io_em_reject_capture(path, st, electrons)
            ions.m = 25.0
            io_em_reject_capture(path, st, electrons, ions)
        end
    end
end

@testset "EM checkpoint electron-only API restores an empty immobile population" begin
    # Empty mobile populations are restored by the shared-empty testset below.
    for State in (EMPIC1D, EMPIC)
        st = State(FourierGrid((4,), (2π,)), 0; mi = 16.0)
        electrons = ParticleSet{1,Float64}(0; q = -1.0)
        init_empic!(st, electrons, nothing)
        mktempdir() do dir
            path = joinpath(dir, "checkpoint.bin")
            save_checkpoint(path, st, electrons)
            target = State(st.g, 1; mi = 25.0)
            e2 = ParticleSet{1,Float64}(1; q = -1.0)
            load_checkpoint!(target, e2, path)
            @test io_em_bytes(target, e2) == io_em_bytes(st, electrons)
            @test all(iszero, Iterators.flatten(io_em_workspaces(target)))
            step_empic!(st, electrons, nothing, 0.01)
            step_empic!(target, e2, nothing, 0.01)
            @test io_em_bytes(target, e2) == io_em_bytes(st, electrons)
            # An immobile checkpoint neither restores nor captures ions.
            extra = ParticleSet{1,Float64}(0; m = 16.0)
            io_em_reject_unchanged(target, e2, extra, path)
            io_em_reject_capture(path, st, electrons, extra)
            archive = joinpath(dir, "archive.bin")
            @test archive_run(archive, st, electrons; rng_seed = 5) == archive
            @test load_archive(archive).state.ions === nothing
        end
    end
end

function io_em_shared_empty(electrons::ParticleSet{D,T}, name, component, mass) where {D,T}
    ions = ParticleSet{D,T}(0; m = mass)
    if name === :x
        ions.x = Base.setindex(ions.x, electrons.x[component], component)
    elseif name === :v
        ions.v = Base.setindex(ions.v, electrons.v[component], component)
    else
        setproperty!(ions, name, getproperty(electrons, name))
    end
    return ions
end

function io_em_empty_weight_wrapper(ps::ParticleSet{D,T}, owner, kind) where {D,T}
    weights = kind === :indices ? view(ones(T, 3), owner.id) : reinterpret(T, owner.id)
    kind === :nested && (weights = view(weights, :))
    return ParticleSet{D,T}(ps.x, ps.v, weights, ps.id, ps.tag, ps.q, ps.m)
end

@testset "EM restart rejects empty wrappers coupled to a resized population" begin
    T = Float64
    for (State, D) in ((EMPIC1D, 1), (EMPIC, 2)), empty_electrons in (true, false)
        g = FourierGrid(ntuple(_ -> 3, D), ntuple(_ -> T(2π), D))
        electrons = ParticleSet{D,T}(empty_electrons ? 0 : 2; q = -one(T))
        ions = ParticleSet{D,T}(empty_electrons ? 3 : 0; m = T(16))
        for ps in (electrons, ions), x in ps.x
            fill!(x, T(0.3))
        end
        st = State(g, nparticles(electrons); mobile = true, mi = T(16))
        # Wrap the empty population's weights around the other population's ids.
        wrap(e, i, kind, owner = nothing) =
            empty_electrons ? (io_em_empty_weight_wrapper(e, something(owner, i), kind), i) :
            (e, io_em_empty_weight_wrapper(i, something(owner, e), kind))
        mktemp() do path, io
            close(io)
            save_checkpoint(path, st, electrons, ions)
            for kind in (:reinterpret, :nested, :indices)
                target = State(g, 1; mobile = true, mi = T(25), c = T(5))
                e2, i2 = wrap(ParticleSet{D,T}(0; q = -1.0), ParticleSet{D,T}(0; m = 25.0), kind)
                io_em_reject_unchanged(target, e2, i2, path)
                io_em_reject_capture(path, target, e2, i2)
                bytes = read(path)
                serialize(path, HybridPlasmaPIC._checkpoint_state(target, e2, i2))
                io_em_reject_unchanged(target, e2, i2, path)
                write(path, bytes)

                # An empty wrapper with an independent backing buffer is valid.
                e2, i2 = wrap(e2, i2, kind, ParticleSet{D,T}(0))
                @test load_checkpoint!(target, e2, i2, path) === target
                @test isequal(io_em_particle_values(e2), io_em_particle_values(electrons))
                @test isequal(io_em_particle_values(i2), io_em_particle_values(ions))
                step_empic!(st, electrons, ions, T(0.001))
                step_empic!(target, e2, i2, T(0.001))
                @test isequal(io_em_fields(target), io_em_fields(st))
                @test isequal(io_em_particle_values(e2), io_em_particle_values(electrons))
                @test isequal(io_em_particle_values(i2), io_em_particle_values(ions))
                save_checkpoint(path, st, electrons, ions)
            end
        end
    end
end

@testset "EM checkpoints reject shared empty storage before resizing either species" begin
    for (State, D) in ((EMPIC1D, 1), (EMPIC, 2))
        st, electrons, ions = io_em_run(State, Val(D); mobile = true)
        step_empic!(st, electrons, ions, 0.002)
        target = State(st.g, 1; mobile = true, mi = 25.0, c = 5.0)
        empty_e = ParticleSet{D,Float64}(0; q = -1.0)
        components = (
            ntuple(d -> (:x, d), D)...,
            ntuple(c -> (:v, c), 3)...,
            (:weight, 1),
            (:id, 1),
            (:tag, 1),
        )
        mktemp() do path, io
            close(io)
            save_checkpoint(path, st, electrons, ions)
            io_em_reject_unchanged(target, empty_e, empty_e, path)
            for (name, component) in components
                shared_i = io_em_shared_empty(empty_e, name, component, st.mi)
                io_em_reject_unchanged(target, empty_e, shared_i, path)
            end
            empty_i = ParticleSet{D,Float64}(0; m = 25.0)
            arrays = (io_em_arrays(empty_e)..., io_em_arrays(empty_i)...)
            @test load_checkpoint!(target, empty_e, empty_i, path) === target
            @test io_em_bytes(target, empty_e, empty_i) == io_em_bytes(st, electrons, ions)
            # Restore resizes the destination arrays in place.
            @test all(map(===, arrays, (io_em_arrays(empty_e)..., io_em_arrays(empty_i)...)))
            st.n_sub = target.n_sub = 3
            step_empic!(st, electrons, ions, 0.003)
            step_empic!(target, empty_e, empty_i, 0.003)
            @test io_em_bytes(target, empty_e, empty_i) == io_em_bytes(st, electrons, ions)

            # Empty saved populations must obey the same independent-storage contract.
            empty_st = State(st.g, 0; mobile = true, mi = st.mi)
            e0 = ParticleSet{D,Float64}(0; q = -1.0)
            i0 = ParticleSet{D,Float64}(0; m = st.mi)
            init_empic!(empty_st, e0, i0)
            save_checkpoint(path, empty_st, e0, i0)
            bytes = read(path)
            saved = deserialize(path)
            for (name, component) in components
                shared_i = io_em_shared_empty(e0, name, component, st.mi)
                io_em_reject_capture(path, empty_st, e0, shared_i)
                # Pack the original empty electron arrays too, preserving the stored alias.
                electrons_record = HybridPlasmaPIC._checkpoint_particle_state(e0)
                ions_record = HybridPlasmaPIC._checkpoint_particle_state(shared_i)
                serialize(path, merge(saved, (electrons = electrons_record, ions = ions_record)))
                io_em_reject_unchanged(target, empty_e, empty_i, path)
                write(path, bytes)
            end
            @test load_checkpoint!(target, empty_e, empty_i, path) === target
            @test io_em_bytes(target, empty_e, empty_i) == io_em_bytes(empty_st, e0, i0)
            @test all(iszero, Iterators.flatten(io_em_workspaces(target)))
            step_empic!(empty_st, e0, i0, 0.01)
            step_empic!(target, empty_e, empty_i, 0.01)
            @test io_em_bytes(target, empty_e, empty_i) == io_em_bytes(empty_st, e0, i0)
        end
    end
end
