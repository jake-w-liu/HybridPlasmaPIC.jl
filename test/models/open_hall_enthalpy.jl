include("support/open_hall.jl")

# One resting CIC ion per node and p=n²/2 give h=n up to a constant.
# Both derivatives of h are exact on the grid, including the wall.
const GUIDE = (3 / 4, 1.0, 0.0)
const DT = 1 / 32
density(x, y) = 2 + x / 2 + (1 + x) * sinpi(y / 4) / 8
electric(x, y) = (-1 / 2 - sinpi(y / 4) / 8, -(1 + x) * π * cospi(y / 4) / 32, 0.0)

function plasma(;
    pressure_force = :enthalpy_gradient,
    closure = PolytropicElectrons(0.5, 1.0, 2.0),
    η = 0.0,
    wall_wave = false,
)
    op = MixedShockOperators((5, 8), (2.0, 8.0))
    ps = ParticleSet{2,Float64}(prod(op.n); q = 1, m = 1)
    for (p, I) in enumerate(CartesianIndices(op.n))
        x, y = (I[1] - 1) / 2, I[2] - 1
        ps.x[1][p], ps.x[2][p] = x, y
        ps.weight[p] = Float64(volume(op, I)) * density(x, y)
    end
    species = [assign_global_particle_ids!(ps)]
    inlet = OpenHallReservoir(1.0, 0.5, 0.0; weight = 1 / 8)
    if wall_wave
        B = (fill(GUIDE[1], op.n), ones(op.n), [cospi(y / 4) for i = 1:5, y = 0:7])
        inlet = CLOSED
    else
        B = nothing
    end
    st = OpenHallHybrid(
        op,
        HybridModel(closure; η),
        species,
        [(CLOSED, inlet)];
        pressure_force,
        B,
        rng = Xoshiro(17),
        normal_field = GUIDE[1],
        targets = (GUIDE[2:3], GUIDE[2:3]),
        ion_boundary = (:specular, wall_wave ? :specular : :absorbing),
        max_levels = 4,
        max_births = 2,
        max_particles = 50,
        max_draws = 64,
    )
    return init!(st, species), species
end

@testset "The barotropic field kicks ions without inducing a magnetic wave" begin
    st, species = plasma()
    f = st.fields
    for I in CartesianIndices(f.n)
        x, y = (I[1] - 1) / 2, I[2] - 1
        @test near(getindex.(f.E, I), electric(x, y))
    end
    B = map(copy, f.B)
    step!(st, species, DT)
    # The uniform oblique field has zero current. The only stage field is
    # electrostatic and the magnetic penalty vanishes on the target.
    @test near(f.B, B)
    r = st.last_report
    # The coarse and first half step share the opening RK stage.
    @test (r.level, r.rhs_evaluations, r.rate_projections, r.births) == (0, 11, 11, 1)
    @test abs(r.field.delta_magnetic) < 1e-12
    @test abs(r.field.raw_identity_defect) < 1e-12
    @test abs(r.kick_energy - r.kick_work) < 1e-12
    @test r.kick_energy > 0
    # The interior ion at (1,1) sees both components of the electric field.
    v = boris((0.0, 0.0, 0.0), electric(1, 1), GUIDE, DT)
    @test near(getindex.(only(species).v, 8), v)
    # A discrete product rule would be needed to cancel the default source.
    direct, ions = plasma(; pressure_force = :pressure_gradient)
    step!(direct, ions, DT)
    @test maximum(abs, direct.fields.B[3]) > 1e-6
    saved = H._checkpoint_state(st, species)
    @test saved.configuration.pressure_force === :barotropic_enthalpy_gradient_v1
    @test open_hall_diagnostics(st).pressure_force === saved.configuration.pressure_force
    @test !haskey(H._checkpoint_state(direct, ions).configuration, :pressure_force)
    check_rejected(
        () -> H._restore_checkpoint_state!(direct, ions, saved),
        "schema or phase",
        direct,
        ions,
    )
    check_inputs(
        "pressure_force must be" => () -> plasma(; pressure_force = :typo),
        "requires density-only" => () -> plasma(; closure = EvolvingElectrons()),
    )
end

@testset "The pressure current work balances both wall fluxes" begin
    # Bz = cos(ky) carries Jx = -k sin(ky). Its work against -Dn integrates
    # to k. Only -D_y n contributes to the Poynting flux at the two walls.
    st, _ = plasma(; wall_wave = true)
    f, k = st.fields, π / 4
    args = (map(similar, f.B), f.B, f.n, f.ui, nothing, nothing, nothing, nothing)
    power = H._open_hall_rate!(st, args...)
    @test near((power.current, power.poynting), (k, -k))
    @test near((power.raw, power.sat, power.total, power.identity), (0, 0, 0, 0))
end

@testset "Restart binds the electric force through deposition and stage replay" begin
    for η in (0.0, 1 / 8)
        check_restart(
            () -> plasma(; η),
            (st, species) -> step!(st, species, DT);
            refused = [
                "fixed configuration must match" =>
                    damage(_ -> :changed, :configuration, :pressure_force),
                "E differs from completed" => damage(up, :fields, :E, 2),
                "gradp differs from completed" => damage(up, :fields, :gradp, 1),
            ],
        )
    end
end
