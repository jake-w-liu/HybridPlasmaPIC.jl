module YeeCPMLTests
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# D1 fixture: ten unit cells, a four-cell lower layer, dt=1/4 and c=1. Ey and Bz
# carry dyadic seeds inside and outside the layer; `nothing` selects the default.
function cpml_fixture(::Type{T}; kappa = T(3), alpha = T(1 // 2)) where {T}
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
# trapezoid average of the stretched derivative X/kappa + psi.
function oracle_sample(F0, psi0, X, delta, profile)
    lambda, kappa, alpha = profile
    A = lambda / kappa + alpha
    B = lambda / kappa^2
    m = 1 + delta * A / 2
    rhs = psi0 - delta * A * psi0 / 2 - delta * B * X
    psi1 = rhs / m
    @test psi1 - psi0 == delta * (-A * (psi0 + psi1) / 2 - B * X)
    # Both D1 updates have beta=-1: dBz/dt = -dEy/dx and dEy/dt = -c^2 dBz/dx.
    F1 = F0 - delta * (X / kappa + (psi0 + psi1) / 2)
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

function oracle_electric!(Ey, psiE, Bz, delta, ::Type{T}, kappa_peak, alpha_peak) where {T}
    for i in eachindex(Ey)
        # Tangential Ey at the PEC walls has no backward difference.
        X = 1 < i < length(Ey) ? Q(Bz[i]) - Q(Bz[i-1]) : zero(Q)
        profile = oracle_profile(Q(i - 1), kappa_peak, alpha_peak)
        F1, psi1 = oracle_sample(Q(Ey[i]), Q(psiE[i]), X, delta, profile)
        Ey[i], psiE[i] = H._from_exact(T, F1), H._from_exact(T, psi1)
    end
    return nothing
end

function oracle_step!(state, ::Type{T}, kappa_peak, alpha_peak) where {T}
    h = Q(1 // 4)
    oracle_magnetic!(state.Bz, state.psiB, state.Ey, h / 2, T, kappa_peak, alpha_peak)
    oracle_electric!(state.Ey, state.psiE, state.Bz, h, T, kappa_peak, alpha_peak)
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
            @test isequal(fields.E[2], state.Ey)
            @test isequal(fields.B[3], state.Bz)
            @test isequal(memory.E[2][2], state.psiE)
            @test isequal(memory.B[3][1], state.psiB)
        end
        # The second step started from nonzero memories inside the layer.
        @test any(!iszero, state.psiE) && any(!iszero, state.psiB)
        # The unseeded polarization, longitudinal components and their memories
        # remain zero.
        @test all(iszero, fields.E[1]) && all(iszero, fields.B[1])
        @test all(iszero, fields.E[3]) && all(iszero, fields.B[2])
        @test all(iszero, memory.E[3][1]) && all(iszero, memory.B[2][2])
        d = pml_diagnostics(pml)
        @test iszero(d.bookkeeping_residual)
        @test d.step == 2
        @test H._checkpoint_state(pml).schema_version === (kappa == 1 ? 1 : 2)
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

@testset "Explicit kappa=1, alpha=0 is the classical schema-1 PML" begin
    for T in (Float32, Float64), D = 1:3
        classical, explicit = identity_fixture(T, D, false), identity_fixture(T, D, true)
        @test isequal(classical.kappa_peak, explicit.kappa_peak)
        @test isequal(classical.alpha_peak, explicit.alpha_peak)
        for _ = 1:12
            step_maxwell!(classical, classical.dt)
            step_maxwell!(explicit, explicit.dt)
        end
        state = H._checkpoint_state(explicit)
        @test state.schema_version === 1 && !haskey(state, :kappa_peak)
        @test isequal(state, H._checkpoint_state(classical))
        @test isequal(pml_diagnostics(explicit), pml_diagnostics(classical))
    end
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

@testset "CFS PML exact budget in two dimensions" begin
    for T in (Float32, Float64)
        pml = cfs_d2_fixture(T)
        for _ = 1:6
            step_maxwell!(pml, pml.dt)
        end
        d = pml_diagnostics(pml)
        @test iszero(d.bookkeeping_residual)
        @test d.electric_memory_square_sum > 0 && d.magnetic_memory_square_sum > 0
        @test H._checkpoint_state(pml).schema_version === 2
    end
end

@testset "CFS admission" begin
    g = YeeGrid((10,), (10.0,); boundaries = (:pec,))
    build(; kwargs...) = YeePML(
        MaxwellVacuum(g);
        dt = 1 / 4,
        cells = ((4, 0),),
        peak_rate = ((2.0, 0.0),),
        kwargs...,
    )
    @test build(kappa_peak = ((3.0, 1.0),), alpha_peak = ((0.5, 0.0),)) isa YeePML
    # dt*(rate+alpha)/2 = (1/4)*(2+5.9)/2 < 1.
    @test build(alpha_peak = ((5.9, 0.0),)) isa YeePML
    for bad in (
        (kappa_peak = ((0.5, 1.0),),),
        (kappa_peak = ((3.0, 2.0),),),
        (kappa_peak = ((NaN, 1.0),),),
        (kappa_peak = ((Inf, 1.0),),),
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

    for T in (Float32, Float64)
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
        vacuum.fields.E[2][6] = floatmax(T)
        vacuum.fields.B[3][5] = floatmax(T)
        vacuum.fields.B[3][6] = -floatmax(T)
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
end

@testset "CFS restart with live memories" begin
    for T in (Float32, Float64), make in (cpml_fixture, cfs_d2_fixture)
        pml = make(T)
        for _ = 1:5
            step_maxwell!(pml, pml.dt)
        end
        d = pml_diagnostics(pml)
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
            @test isequal(H._checkpoint_state(restored), saved)
            @test isequal(H._checkpoint_state(archived), saved)
            for _ = 1:5, model in (pml, restored, archived)
                step_maxwell!(model, model.dt)
            end
            reference = H._checkpoint_state(pml)
            @test isequal(H._checkpoint_state(restored), reference)
            @test isequal(H._checkpoint_state(archived), reference)
        end
    end

    for T in (Float32, Float64)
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
        corrupt = merge(modern, (kappa_peak = ((T(4), one(T)),),))
        @test_throws ArgumentError H._restore_checkpoint_state!(cfs, corrupt)
        corrupt = merge(modern, (alpha_peak = ((T(1 // 4), zero(T)),),))
        @test_throws ArgumentError H._restore_checkpoint_state!(cfs, corrupt)
        @test isequal(H._checkpoint_state(cfs), modern)
        @test isequal(H._checkpoint_state(classical), legacy)
        # A matching schema-2 state still restores.
        H._restore_checkpoint_state!(cfs, modern)
        @test isequal(H._checkpoint_state(cfs), modern)
    end
end

function pulse_vacuum(g)
    vacuum = MaxwellVacuum(g)
    bump(x) = abs(x - 0.42) < 1 / 12 ? cospi(6 * (x - 0.42))^2 : 0.0
    for (a, family, c) in ((vacuum.fields.E[2], :electric, 2), (vacuum.fields.B[3], :magnetic, 3))
        a .= bump.(only(yee_coordinates(g, family, c)))
    end
    return vacuum
end

function return_energy(m)
    # E - cB is the inward characteristic at the high x face. Centering
    # adjacent staggered B at every interior E sample gives a fixed monitor.
    E, B = m.fields.E[2], m.fields.B[3]
    x = only(yee_coordinates(m.g, :electric, 2))
    return m.g.dx[1] *
           sum((E[i] - (B[i-1] + B[i]) / 2)^2 / 4 for i = 2:(length(E)-1) if 1 / 4 <= x[i] <= 2 / 3)
end

# Measurement only: no reflection tolerance has been derived for this layer.
@testset "Logged normal pulse return for classical and CFS layers" begin
    g = YeeGrid((64,), (1.0,); boundaries = (:pec,))
    h = 1 / 128
    layer(kappa, alpha) = init!(
        YeePML(
            pulse_vacuum(g);
            dt = h,
            cells = ((0, 16),),
            peak_rate = ((0.0, 64.0),),
            kappa_peak = ((1.0, kappa),),
            alpha_peak = ((0.0, alpha),),
        ),
    )
    classical, cfs = layer(1.0, 0.0), layer(2.0, 16.0)
    initial_energy = em_field_energy(classical)
    for _ = 1:144
        step_maxwell!(classical, h)
        step_maxwell!(cfs, h)
    end
    returned_classical, returned_cfs = return_energy(classical.inner), return_energy(cfs.inner)
    @test isfinite(returned_classical) && isfinite(returned_cfs)
    @test iszero(pml_diagnostics(classical).bookkeeping_residual)
    @test iszero(pml_diagnostics(cfs).bookkeeping_residual)
    @info "PML normal pulse return" returned_classical returned_cfs initial_energy
end
end
