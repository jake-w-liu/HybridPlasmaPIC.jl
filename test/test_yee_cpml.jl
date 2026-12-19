module YeeCPMLTests
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# D1 fixture: ten unit cells, a four-cell lower layer, dt=1/4 and c=1. Ey and Bz
# carry dyadic seeds inside and outside the layer; `nothing` selects the default.
function cpml_fixture(::Type{T}; kappa = T(3), alpha = T(1 // 2), settings...) where {T}
    g = YeeGrid((10,), (T(10),); boundaries = (:pec,))
    vacuum = MaxwellVacuum(g; c = one(T))
    Ey, Bz = vacuum.fields.E[2], vacuum.fields.B[3]
    Ey[2], Ey[4], Ey[5], Ey[7] = T(1 // 2), T(-3 // 4), T(1 // 4), one(T)
    Bz[1], Bz[3], Bz[4], Bz[8] = T(-1 // 8), T(1 // 4), T(3 // 8), T(-1 // 2)
    pml = YeePML(
        vacuum;
        dt = T(1 // 4),
        cells = ((4, 0),),
        peak_rate = ((T(2), zero(T)),),
        profile = :quadratic,
        kappa_peak = kappa === nothing ? nothing : ((kappa, one(T)),),
        alpha_peak = alpha === nothing ? nothing : ((alpha, zero(T)),),
        settings...,
    )
    return init!(pml)
end

# Independent lower-layer profiles at physical Yee coordinate x (dx=1, width 4):
# lambda = 2*eta^2, kappa = 1+(kappa_peak-1)*eta^2, alpha = alpha_peak*(1-eta).
function oracle_profile(x, kappa_peak, alpha_peak)
    x < 4 || return (zero(Q), one(Q), zero(Q))
    eta = (4 - x) / 4
    return (2 * eta^2, 1 + (kappa_peak - 1) * eta^2, alpha_peak * (1 - eta))
end

# One frozen-X trapezoid step of psi' = -(lambda/kappa+alpha)*psi - (lambda/kappa^2)*X,
# solved as the 1x1 linear equation m*psi1 = rhs; the field then advances by the
# trapezoid average of the stretched derivative X/kappa + psi, less a prescribed impulse.
function oracle_sample(F0, psi0, X, delta, profile, impulse = zero(Q))
    lambda, kappa, alpha = profile
    A = lambda / kappa + alpha
    B = lambda / kappa^2
    m = 1 + delta * A / 2
    rhs = psi0 - delta * A * psi0 / 2 - delta * B * X
    psi1 = rhs / m
    @test psi1 - psi0 == delta * (-A * (psi0 + psi1) / 2 - B * X)
    # Both D1 updates have beta=-1: dBz/dt = -dEy/dx and dEy/dt = -c^2 dBz/dx.
    F1 = F0 - delta * (X / kappa + (psi0 + psi1) / 2) - impulse
    return F1, psi1
end

function oracle_magnetic!(Bz, psiB, Ey, delta, ::Type{T}, kappa_peak, alpha_peak) where {T}
    for i in eachindex(Bz)
        X = Q(Ey[i+1]) - Q(Ey[i])
        profile = oracle_profile(Q(i) - 1 // 2, kappa_peak, alpha_peak)
        F1, psi1 = oracle_sample(Q(Bz[i]), Q(psiB[i]), X, delta, profile)
        Bz[i], psiB[i] = H._from_exact(T, F1), H._from_exact(T, psi1)
    end
    return nothing
end

function oracle_electric!(Ey, psiE, Bz, delta, ::Type{T}, kappa_peak, alpha_peak, Iy) where {T}
    for i in eachindex(Ey)
        # Tangential Ey at the PEC walls has no backward difference.
        X = 1 < i < length(Ey) ? Q(Bz[i]) - Q(Bz[i-1]) : zero(Q)
        profile = oracle_profile(Q(i - 1), kappa_peak, alpha_peak)
        F1, psi1 = oracle_sample(Q(Ey[i]), Q(psiE[i]), X, delta, profile, Q(Iy[i]))
        Ey[i], psiE[i] = H._from_exact(T, F1), H._from_exact(T, psi1)
    end
    return nothing
end

function oracle_step!(state, ::Type{T}, kappa_peak, alpha_peak, Iy = zero(state.Ey)) where {T}
    h = Q(1 // 4)
    oracle_magnetic!(state.Bz, state.psiB, state.Ey, h / 2, T, kappa_peak, alpha_peak)
    oracle_electric!(state.Ey, state.psiE, state.Bz, h, T, kappa_peak, alpha_peak, Iy)
    oracle_magnetic!(state.Bz, state.psiB, state.Ey, h / 2, T, kappa_peak, alpha_peak)
    return state
end

@testset "CFS PML matches an independent trapezoid ADE oracle" begin
    for T in (Float32, Float64), (kappa, alpha) in ((3, 1 // 2), (1, 0))
        pml = cpml_fixture(T; kappa = T(kappa), alpha = T(alpha))
        fields, memory = pml.inner.fields, pml._memory
        state = (
            Ey = copy(fields.E[2]),
            Bz = copy(fields.B[3]),
            psiE = zeros(T, length(fields.E[2])),
            psiB = zeros(T, length(fields.B[3])),
        )
        for _ = 1:2
            step_maxwell!(pml, pml.dt)
            oracle_step!(state, T, Q(kappa), Q(alpha))
            @test isequal((fields.E[2], fields.B[3]), (state.Ey, state.Bz))
            @test isequal((memory.E[2][2], memory.B[3][1]), (state.psiE, state.psiB))
        end
        # The second step started from nonzero memories inside the layer.
        @test any(!iszero, state.psiE) && any(!iszero, state.psiB)
        # The unseeded polarization, longitudinal components and their memories
        # remain zero.
        @test all(a -> all(iszero, a), (fields.E[1], fields.B[1], fields.E[3], fields.B[2]))
        @test all(iszero, memory.E[3][1]) && all(iszero, memory.B[2][2])
        d = pml_diagnostics(pml)
        @test iszero(d.bookkeeping_residual) && d.step == 2
        @test H._checkpoint_state(pml).schema_version === (kappa == 1 ? 1 : 2)
    end
end

# The current ledger is a struct holding arrays, which `isequal` compares by identity.
contents(x) = x
contents(x::Union{H._YeePMLCurrent,H._YeePMLCurrentWitness}) =
    ntuple(i -> contents(getfield(x, i)), fieldcount(typeof(x)))
contents(saved::NamedTuple) = map(contents, saved)
contents(model::YeePML) = contents(H._checkpoint_state(model))

@testset "Prescribed current in the electric stage, schema $schema" for (schema, kappa, alpha) in
                                                                        ((3, 1, 0), (4, 3, 1 // 2))
    for T in (Float32, Float64)
        driven(; prescribed_current = true) =
            cpml_fixture(T; kappa = T(kappa), alpha = T(alpha), prescribed_current)
        pml = driven()
        fields, memory = pml.inner.fields, pml._memory
        state = (
            Ey = copy(fields.E[2]),
            Bz = copy(fields.B[3]),
            psiE = zeros(T, length(fields.E[2])),
            psiB = zeros(T, length(fields.B[3])),
        )
        # One source lies inside the layer and one outside it.
        impulse = map(zero, fields.E)
        impulse[2][3], impulse[2][8] = T(1 // 8), T(-3 // 16)
        total = zero(Q)
        # The second step is source-free on the same driven clock.
        for active in (true, false, true)
            before = copy(state.Ey)
            active ? step_maxwell!(pml, pml.dt, impulse) : step_maxwell!(pml, pml.dt)
            Iy = active ? impulse[2] : zero(impulse[2])
            oracle_step!(state, T, Q(kappa), Q(alpha), Iy)
            @test isequal((fields.E[2], fields.B[3]), (state.Ey, state.Bz))
            @test isequal((memory.E[2][2], memory.B[3][1]), (state.psiE, state.psiB))
            # dx = 1
            work = sum(Q.(Iy) .* (Q.(before) .+ Q.(state.Ey))) / 2
            total += work
            d = pml_diagnostics(pml)
            @test d.last_source_work == work && d.total_source_work == total
            @test iszero(work) != active && iszero(d.bookkeeping_residual)
        end

        saved = deepcopy(H._checkpoint_state(pml))
        @test saved.schema_version === schema
        restored, archived = driven(), driven()
        mktempdir() do dir
            raw, archive = joinpath(dir, "driven.bin"), joinpath(dir, "driven.archive")
            save_checkpoint(raw, pml)
            archive_run(archive, pml; rng_seed = 0)
            load_checkpoint!(restored, raw)
            load_archive!(archived, archive)
        end
        @test all(model -> isequal(contents(model), contents(saved)), (restored, archived))
        foreach(model -> step_maxwell!(model, model.dt, impulse), (pml, restored, archived))
        @test all(model -> isequal(contents(model), contents(pml)), (restored, archived))

        # Restore recomputes the latest work, and the current policies must match.
        altered = deepcopy(saved)
        altered.current.witness.impulse[2][3] += T(1 // 8)
        target = driven()
        untouched = deepcopy(contents(target))
        @test_throws ArgumentError H._restore_checkpoint_state!(target, altered)
        @test isequal(contents(target), untouched)
        free = driven(; prescribed_current = false)
        @test_throws ArgumentError H._restore_checkpoint_state!(free, saved)
        # A longitudinal current and a current on a conducting wall are rejected.
        for (component, node) in ((1, 4), (2, 1), (3, 11))
            bad = map(copy, impulse)
            bad[component][node] = one(T)
            @test_throws ArgumentError step_maxwell!(target, target.dt, bad)
            @test isequal(contents(target), untouched)
        end
        # A zero impulse is the same step as no impulse.
        other = driven()
        step_maxwell!(target, target.dt, map(zero, impulse))
        step_maxwell!(other, other.dt)
        @test isequal(contents(target), contents(other))
    end
end

function identity_fixture(::Type{T}, D, explicit::Bool) where {T}
    g = YeeGrid(ntuple(d -> 8 + d, D), ntuple(d -> T(8 + d), D); boundaries = ntuple(_ -> :pec, D))
    vacuum = MaxwellVacuum(g; c = one(T))
    for c = 1:3, a in (vacuum.fields.E[c], vacuum.fields.B[c]), I in CartesianIndices(a)
        a[I] = T(sin(0.3 * sum(Tuple(I)) + c) * exp(-0.01 * sum(abs2, Tuple(I) .- 5)))
    end
    apply_yee_pec!(vacuum.fields, g)
    # `nothing` is the documented default for both keywords.
    kappa_peak = explicit ? ntuple(_ -> (one(T), one(T)), D) : nothing
    alpha_peak = explicit ? ntuple(_ -> (zero(T), zero(T)), D) : nothing
    pml = YeePML(
        vacuum;
        dt = T(0.4) * maxwell_cfl(vacuum),
        cells = ntuple(_ -> (2, 2), D),
        peak_rate = ntuple(_ -> (T(2), T(2)), D),
        profile = :cubic,
        kappa_peak,
        alpha_peak,
    )
    return init!(pml)
end

function cfs_d2_fixture(::Type{T}) where {T}
    g = YeeGrid((9, 10), (T(9), T(10)); boundaries = (:pec, :pec))
    vacuum = MaxwellVacuum(g; c = one(T))
    for c = 1:3, a in (vacuum.fields.E[c], vacuum.fields.B[c]), I in CartesianIndices(a)
        a[I] = T(sin(0.7 * I[1] + 0.3 * I[2] + c) / 4)
    end
    apply_yee_pec!(vacuum.fields, g)
    pml = YeePML(
        vacuum;
        dt = T(1 // 4),
        cells = ((3, 2), (0, 3)),
        peak_rate = ((T(2), T(1)), (zero(T), T(3))),
        kappa_peak = ((T(3), T(2)), (one(T), T(4))),
        alpha_peak = ((T(1 // 2), T(1 // 4)), (zero(T), one(T))),
    )
    return init!(pml)
end

# Apply f to every stored memory. Suppressed axes hold nothing.
each_memory(f, memory) = map(pair -> map(a -> a === nothing ? nothing : f(a), pair), memory)

# The stage in plain rationals, from the stretched equations in docs/YEE_PML.md.
function rational_stage(pml, old, source, memory, delta, electric)
    g, T = pml.inner.g, typeof(pml.dt)
    c2 = Q(pml.inner.c)^2
    beta = electric ? c2 : -one(Q)
    tables = (pml._axis_rate, pml._axis_kappa, pml._axis_alpha)
    out, next, exchange = map(similar, old), each_memory(copy, memory), zero(Q)
    for c = 1:3, I in CartesianIndices(old[c])
        # A suppressed axis has no derivative. Its curl sign is +1 for c+1 and -1 for c+2.
        rows = map((1, 2)) do slot
            axis = mod1(c + slot, 3)
            axis > 2 && return (zero(Q), zero(Q))
            X = H._yee_difference_exact(source[mod1(c + 3 - slot, 3)], I, axis, g, !electric)
            sample = H._yee_node(electric, c, axis) ? 1 : 2
            lambda, kappa, alpha = map(table -> table[axis][sample][I[axis]], tables)
            psi = Q(memory[c][slot][I])
            a, b = delta * (lambda / kappa + alpha) / 2, delta * lambda / kappa^2
            psi1 = ((1 - a) * psi - b * X) / (1 + a)
            next[c][slot][I] = H._from_exact(T, psi1)
            stored = Q(next[c][slot][I])
            return (X / kappa + (psi + psi1) / 2, X / kappa - X + (psi + stored) / 2)
        end
        out[c][I] = H._from_exact(T, Q(old[c][I]) + beta * delta * (rows[1][1] - rows[2][1]))
        mean = (Q(old[c][I]) + Q(out[c][I])) / 2
        exchange += (electric ? -c2 : c2) * delta * mean * (rows[1][2] - rows[2][2])
    end
    return out, next, exchange
end

@testset "Layer stages equal their rational expression" begin
    for T in (Float32, Float64)
        pml = cfs_d2_fixture(T)
        step_maxwell!(pml, pml.dt)
        fields = pml.inner.fields
        for electric in (true, false), tiny in (false, true)
            # Tiny Float64 entries need the rational path. Tiny Float32 entries are subnormal.
            old, source = electric ? (fields.E, fields.B) : (fields.B, fields.E)
            opening = electric ? pml._memory.E : pml._memory.B
            if tiny
                scale = T === Float32 ? T(2)^-140 : T(2)^-1040
                old, source = map(a -> scale .* a, old), map(a -> scale .* a, source)
                opening = each_memory(a -> scale .* a, opening)
            end
            delta = Q(pml.dt)
            out, closing = map(similar, old), each_memory(similar, opening)
            c2 = Q(pml.inner.c)^2
            exchange =
                H._yp_stage!(out, old, source, closing, opening, pml, delta, c2, Q(3), electric)
            expected, memories, total = rational_stage(pml, old, source, opening, delta, electric)
            @test isequal(out, expected) && isequal(closing, memories)
            @test exchange == 3total && !iszero(total)
        end
    end
end

@testset "Explicit kappa=1, alpha=0 is the classical schema-1 PML" begin
    for T in (Float32, Float64), D = 1:3
        classical = identity_fixture(T, D, false)
        explicit = identity_fixture(T, D, true)
        @test isequal(classical.kappa_peak, explicit.kappa_peak)
        @test isequal(classical.alpha_peak, explicit.alpha_peak)
        for _ = 1:4
            step_maxwell!(classical, classical.dt)
            step_maxwell!(explicit, explicit.dt)
        end
        state = H._checkpoint_state(explicit)
        @test state.schema_version === 1 && !haskey(state, :kappa_peak)
        @test isequal(state, H._checkpoint_state(classical))
        @test isequal(pml_diagnostics(explicit), pml_diagnostics(classical))
        # Classical layers sit on both faces of every axis here.
        @test iszero(pml_diagnostics(classical).bookkeeping_residual)
    end
end

@testset "CFS admission" begin
    g = YeeGrid((10,), (10.0,); boundaries = (:pec,))
    build(; kwargs...) =
        YeePML(MaxwellVacuum(g); dt = 0.25, cells = ((4, 0),), peak_rate = ((2.0, 0.0),), kwargs...)
    @test build(kappa_peak = ((3.0, 1.0),), alpha_peak = ((0.5, 0.0),)) isa YeePML
    # dt*(rate+alpha)/2 = (1/4)*(2+5.9)/2 < 1.
    @test build(alpha_peak = ((5.9, 0.0),)) isa YeePML
    for bad in (
        (kappa_peak = ((0.5, 1.0),),),
        (kappa_peak = ((3.0, 2.0),),),
        (kappa_peak = ((NaN, 1.0),),),
        (kappa_peak = ((3.0, 1.0, 1.0),),),
        (kappa_peak = (3.0, 1.0),),
        (kappa_peak = [(3.0, 1.0)],),
        (kappa_peak = (("3", 1.0),),),
        (alpha_peak = ((-0.5, 0.0),),),
        (alpha_peak = ((0.5, 0.25),),),
        (alpha_peak = ((NaN, 0.0),),),
        (alpha_peak = ((0.5,),),),
        # dt*(rate+alpha)/2 = (1/4)*(2+6)/2 is not strictly below one.
        (alpha_peak = ((6.0, 0.0),),),
    )
        @test_throws ArgumentError build(; bad...)
    end
    # CFS parameters on a periodic (layer-free) axis.
    periodic = YeeGrid((10,), (10.0,); boundaries = (:periodic,))
    for bad in ((kappa_peak = ((2.0, 1.0),),), (alpha_peak = ((0.0, 0.5),),))
        @test_throws ArgumentError YeePML(
            MaxwellVacuum(periodic);
            dt = 1 / 4,
            cells = ((0, 0),),
            peak_rate = ((0.0, 0.0),),
            bad...,
        )
    end

    T = Float64
    pml = cpml_fixture(T)
    step_maxwell!(pml, pml.dt)
    before = deepcopy(H._checkpoint_state(pml))
    @test_throws ArgumentError step_maxwell!(pml, pml.dt / 2)
    @test_throws ArgumentError step_maxwell!(pml, pml.dt, map(zero, pml.inner.fields.E))
    @test isequal(H._checkpoint_state(pml), before)

    # An interior electric overflow rejects after the first magnetic half
    # stage has written private candidates and memories.
    grid = YeeGrid((10,), (T(10),); boundaries = (:pec,))
    vacuum = MaxwellVacuum(grid; c = one(T))
    vacuum.fields.E[2][6], vacuum.fields.B[3][5], vacuum.fields.B[3][6] =
        floatmax(T), floatmax(T), -floatmax(T)
    overflow = init!(
        YeePML(
            vacuum;
            dt = T(1 // 4),
            cells = ((4, 0),),
            peak_rate = ((T(2), zero(T)),),
            kappa_peak = ((T(3), one(T)),),
            alpha_peak = ((T(1 // 2), zero(T)),),
        ),
    )
    saved = deepcopy(H._checkpoint_state(overflow))
    @test_throws ArgumentError step_maxwell!(overflow, overflow.dt)
    @test isequal(H._checkpoint_state(overflow), saved)
end

# Also the exact two-dimensional CFS budget: the D2 fixture has CFS layers on
# both faces of x and the upper face of y.
@testset "CFS restart with live memories" begin
    T = Float64
    for make in (cpml_fixture, cfs_d2_fixture)
        pml = make(T)
        for _ = 1:3
            step_maxwell!(pml, pml.dt)
        end
        d = pml_diagnostics(pml)
        @test iszero(d.bookkeeping_residual)
        @test d.electric_memory_square_sum > 0 && d.magnetic_memory_square_sum > 0
        saved = deepcopy(H._checkpoint_state(pml))
        @test saved.schema_version === 2
        @test isequal(saved.kappa_peak, pml.kappa_peak) && isequal(saved.alpha_peak, pml.alpha_peak)
        mktempdir() do dir
            raw, archive = joinpath(dir, "cpml.bin"), joinpath(dir, "cpml.archive")
            save_checkpoint(raw, pml)
            archive_run(archive, pml; rng_seed = 0)
            restored, archived = make(T), make(T)
            load_checkpoint!(restored, raw)
            load_archive!(archived, archive)
            @test isequal(map(H._checkpoint_state, (restored, archived)), (saved, saved))
            for _ = 1:3, model in (pml, restored, archived)
                step_maxwell!(model, model.dt)
            end
            reference = H._checkpoint_state(pml)
            @test isequal(map(H._checkpoint_state, (restored, archived)), (reference, reference))
        end
    end

    cfs = cpml_fixture(T)
    classical = cpml_fixture(T; kappa = nothing, alpha = nothing)
    step_maxwell!(cfs, cfs.dt)
    step_maxwell!(classical, classical.dt)
    modern = deepcopy(H._checkpoint_state(cfs))
    legacy = deepcopy(H._checkpoint_state(classical))
    @test modern.schema_version === 2 && legacy.schema_version === 1
    @test !haskey(legacy, :kappa_peak) && !haskey(legacy, :alpha_peak)
    @test_throws ArgumentError H._restore_checkpoint_state!(cfs, legacy)
    @test_throws ArgumentError H._restore_checkpoint_state!(classical, modern)
    for corrupt in (
        merge(modern, (kappa_peak = ((T(4), one(T)),),)),
        merge(modern, (alpha_peak = ((T(1 // 4), zero(T)),),)),
    )
        @test_throws ArgumentError H._restore_checkpoint_state!(cfs, corrupt)
    end
    @test isequal(H._checkpoint_state(cfs), modern)
    @test isequal(H._checkpoint_state(classical), legacy)
    # A matching schema-2 state still restores.
    H._restore_checkpoint_state!(cfs, modern)
    @test isequal(H._checkpoint_state(cfs), modern)
end
end
