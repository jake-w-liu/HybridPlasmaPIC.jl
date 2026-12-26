mutable struct DistributedElectrostaticPIC{T,G,R,P}
    const g::G
    const E::NTuple{3,R}
    const rho::R
    const background_charge::T
    const neutrality::Symbol
    const charge_rtol::T
    const grid_dc::Symbol
    const shape::HybridPlasmaPIC.ShapeFunction
    const owners::Vector{P}
    const _species_scalars::Vector{Tuple{T,T}}
    const initialized::Base.RefValue{Bool}
    const primed::Base.RefValue{Bool}
    const last_dt::Base.RefValue{T}
    const time::Base.RefValue{T}
    const step::Base.RefValue{Int}
    const _candidate_E::NTuple{3,R}
    const _candidate_rho::R
    const _staged::Vector{P}
    const _layout::_PencilParticleLayout
end

function _pencil_es_mode(::Type{T}) where {T}
    Base.rounding(T) === RoundNearest && !Base.get_zero_subnormals() || throw(
        ArgumentError(
            "distributed electrostatic PIC requires nearest rounding and gradual underflow",
        ),
    )
    return nothing
end

_pencil_es_phase(model) =
    _pencil_pic_phase_values(model.primed[], model.last_dt[], model.time[], model.step[])

# The cached binding: a restore can replace particles whose present values are stale.
function _pencil_es_bound_config(model::DistributedElectrostaticPIC{T}) where {T}
    configuration = (
        T = T,
        n = model.g.n,
        L = model.g.L,
        dx = model.g.dx,
        background_charge = model.background_charge,
        neutrality = model.neutrality,
        charge_rtol = model.charge_rtol,
        grid_dc = model.grid_dc,
        species_scalars = Tuple(model._species_scalars),
        owned_ranges = Tuple(model._layout.by_rank),
    )
    return merge(configuration, _pencil_shape_configuration(model.shape))
end

function _pencil_es_agreement(
    model::DistributedElectrostaticPIC{T},
    species,
    context;
    ready = true,
    factors = ready,
    standalone = true,
) where {T}
    agreed = _agree_configuration(model.g.fft.comm, context) do
        _pencil_es_mode(T)
        _pencil_model_species(model, species; bound = ready, factors)
        if ready
            model.initialized[] ||
                throw(ArgumentError("initialize distributed electrostatic PIC before use"))
            _pencil_es_phase(model)
            _finite_vector_magnitude(model.E)
            _finite_magnitude(model.rho)
        end
        (
            (_pencil_es_bound_config(model), Tuple((ps.q, ps.m) for ps in species)),
            ready ?
            (model.initialized[], model.primed[], model.last_dt[], model.time[], model.step[]) :
            (),
        )
    end
    if ready && standalone
        _pencil_pic_rounded_clock(model.time[], model.step[], model.last_dt[])
    end
    return agreed
end

"""
    distributed_electrostatic_pic(grid, species; grid_dc, background_charge=0,
                                 neutrality=:require, charge_rtol=64eps(T), shape=CIC())

Collectively allocate a periodic 3D CPU Float32/64 rank-owned electrostatic PIC
collection. Each rank supplies the same ordered species (empty local populations
are valid), using independent Vector-backed ParticleSets with finite signed q,
positive finite m and nonnegative finite weights. Initialize with `init_espic!`.

`grid_dc=:project` is required explicitly: physical neutrality is checked against
original particle/background charge, whereas represented deposited-grid charge
is separately projected by the canonical Poisson zero-mode policy and reported.
CIC, TSC or PCS charge contributions retain original factors through exact rank
routing and one density rounding. Gather and leapfrog reuse their canonical
owners. Component arrays may be
replaced on migration while ParticleSet owners remain stable. No global field or
population is replicated. The caller owns its communicator/grid lifetime and must
exclude concurrent use. See `docs/DISTRIBUTED_ELECTROSTATIC_IMPLEMENTATION.md`.
"""
function HybridPlasmaPIC.distributed_electrostatic_pic(
    g::DistributedFourierGrid{T},
    species;
    grid_dc = nothing,
    background_charge = zero(T),
    neutrality = :require,
    charge_rtol = 64eps(T),
    shape = HybridPlasmaPIC.CIC(),
) where {T}
    context = "Distributed electrostatic PIC"
    layout = HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "ownership construction") do
        _pencil_particle_layout(g)
    end
    parameters = _agree_configuration(g.fft.comm, context) do
        _pencil_es_mode(T)
        _pencil_require_particle_shape(shape)
        _pencil_require_populations(species, T)
        neutrality in (:require, :neutralize) ||
            throw(ArgumentError("neutrality must be :require or :neutralize"))
        grid_dc === :project || throw(ArgumentError("grid_dc must explicitly be :project"))
        background_charge isa Real && charge_rtol isa Real ||
            throw(ArgumentError("background_charge and charge_rtol must be real"))
        background =
            HybridPlasmaPIC._require_finite_real("background_charge", background_charge, T)
        rtol = HybridPlasmaPIC._require_finite_nonnegative_real("charge_rtol", charge_rtol, T)
        T,
        g.n,
        g.L,
        g.dx,
        background,
        neutrality,
        rtol,
        grid_dc,
        Tuple((ps.q, ps.m) for ps in species),
        Tuple(layout.by_rank),
        shape
    end
    return HybridPlasmaPIC._mpi_collective_stage(g.fft.comm, context, "model allocation") do
        P = _PencilParticle{T}
        DistributedElectrostaticPIC(
            g,
            ntuple(_ -> HybridPlasmaPIC.distributed_field(g), 3),
            HybridPlasmaPIC.distributed_field(g),
            parameters[5],
            parameters[6],
            parameters[7],
            parameters[8],
            last(parameters),
            P[ps for ps in species],
            Tuple{T,T}[(ps.q, ps.m) for ps in species],
            Ref(false),
            Ref(false),
            Ref(zero(T)),
            Ref(zero(T)),
            Ref(0),
            ntuple(_ -> HybridPlasmaPIC.distributed_field(g), 3),
            HybridPlasmaPIC.distributed_field(g),
            P[],
            layout,
        )
    end
end

function _pencil_es_fields!(model, species, context)
    _pencil_pic_charges(model, species, context)
    _pencil_deposit_charge!(model._candidate_rho, model, species, context)
    # Explicit stored policy: do not weaken the standalone strict :require API.
    HybridPlasmaPIC.distributed_poisson_field!(
        model._candidate_E,
        model._candidate_rho,
        model.g;
        neutrality = :neutralize,
    )
    return nothing
end

function _pencil_es_stages!(model, species, context)
    return HybridPlasmaPIC._mpi_collective_stage(model.g.fft.comm, context, "particle staging") do
        HybridPlasmaPIC._pic_prepare_species_stages!(model._staged, species)
        for ps in model._staged
            HybridPlasmaPIC.apply_periodic!(ps, ntuple(_ -> zero(eltype(ps)), 3), model.g.L)
        end
        model._staged
    end
end

function _pencil_es_publish_fields!(model)
    foreach((model.E..., model.rho), (model._candidate_E..., model._candidate_rho)) do out, a
        copyto!(parent(out), parent(a))
    end
    return model
end

# Every rank has accepted the prepared particles and fields, so nothing here can fail.
function _pencil_es_commit!(
    model,
    species,
    prepared;
    reset = false,
    dt = model.last_dt[],
    clock = (model.time[], model.step[]),
)
    for (ps, replacement) in zip(species, prepared)
        HybridPlasmaPIC._publish_particle_replacement!(ps, replacement)
    end
    _pencil_es_publish_fields!(model)
    copyto!(model.owners, species)
    map!(ps -> (ps.q, ps.m), model._species_scalars, species)
    model.initialized[] = true
    model.primed[] = reset ? false : model.primed[]
    model.last_dt[] = reset ? zero(dt) : dt
    model.time[], model.step[] = clock
    return model
end

"""
    init_espic!(model::DistributedElectrostaticPIC, species)

Collectively wrap/redistribute supplied full-time particles, form the common
field and publish together. Initialization resets time/step and leapfrog phase;
call `poisson_E!(model)` to refresh sources without resetting an existing phase.
"""
function HybridPlasmaPIC.init_espic!(model::DistributedElectrostaticPIC{T}, species) where {T}
    context = "Distributed electrostatic initialization"
    _pencil_es_agreement(model, species, context; ready = false)
    staged = _pencil_es_stages!(model, species, context)
    prepared = _pencil_migrate(staged, model.g, model._layout, context)
    _pencil_es_fields!(model, prepared, context)
    return _pencil_es_commit!(
        model,
        species,
        prepared;
        reset = true,
        dt = zero(T),
        clock = (zero(T), 0),
    )
end

"Collectively refresh bound particles/density/E, including redistribution, without changing the velocity half level or clock."
function HybridPlasmaPIC.poisson_E!(model::DistributedElectrostaticPIC)
    context = "Distributed electrostatic refresh"
    species = model.owners
    _pencil_es_agreement(model, species, context; factors = false)
    staged = _pencil_es_stages!(model, species, context)
    prepared = _pencil_migrate(staged, model.g, model._layout, context)
    _pencil_es_fields!(model, prepared, context)
    _pencil_es_commit!(model, species, prepared)
    return model.E
end

# Includes canonical private first-step priming, but no public phase store.
function _pencil_es_advance_candidate!(model, species, h, context)
    staged = _pencil_es_stages!(model, species, context)
    gathers = only(_pencil_gather((model.E,), model, staged, context))
    HybridPlasmaPIC._mpi_collective_stage(model.g.fft.comm, context, "canonical particle push") do
        for (ps, field) in zip(staged, gathers)
            HybridPlasmaPIC._espic_push!(ps, field, model.g, h, model.primed[], model.last_dt[])
        end
    end
    prepared = _pencil_migrate(staged, model.g, model._layout, context)
    _pencil_es_fields!(model, prepared, context)
    return prepared
end

"""
    step_espic!(model::DistributedElectrostaticPIC, species, dt)

Collectively gather old E, apply the shared staggered mover, route complete
particles to their new owners and solve the new charge/E. All public particles,
fields and phase/clocks commit after final collective success. Recoverable local
failure preserves them; scratch may change. MPI loss/fatal resource failure is
excluded. Zero converted dt validates then leaves the complete state unchanged.
"""
function HybridPlasmaPIC.step_espic!(model::DistributedElectrostaticPIC{T}, species, dt) where {T}
    context = "Distributed electrostatic step"
    _pencil_es_agreement(model, species, context)
    h, next_time, next_step = _agree_configuration(model.g.fft.comm, context) do
        dt isa Real || throw(ArgumentError("distributed electrostatic dt must be real"))
        h = HybridPlasmaPIC._require_resolved_dt(
            context,
            HybridPlasmaPIC._validated_nonnegative_dt(T, dt; name = context),
        )
        if HybridPlasmaPIC._particle_stored_zero(h)
            h, model.time[], model.step[]
        else
            next_time, next_step =
                HybridPlasmaPIC._validated_step_clock(model.time[], model.step[], h)
            h, next_time, next_step
        end
    end
    HybridPlasmaPIC._mpi_collective_stage(
        model.g.fft.comm,
        context,
        "current particle ownership",
    ) do
        _pencil_owned_particles(species, model.g, model._layout)
    end
    HybridPlasmaPIC._particle_stored_zero(h) && return model
    prepared = _pencil_es_advance_candidate!(model, species, h, context)
    _pencil_es_commit!(model, species, prepared; dt = h, clock = (next_time, next_step))
    model.primed[] = true
    return model
end

"""
    electrostatic_diagnostics(model::DistributedElectrostaticPIC, species)

Collective exact physical/grid charge ledgers, global particle count, momentum,
kinetic and field energy, time/step and stored half-velocity offset. Charges/volumes
remain rational; global energies and momentum components round once after exact
scalar reduction. Momentum uses the stored carried velocity half level. No field
or population is gathered. The ledgers separate physical-policy and represented-grid
compensators; these are descriptions of the same projection, not two additions.
"""
function HybridPlasmaPIC.electrostatic_diagnostics(
    model::DistributedElectrostaticPIC{T},
    species,
) where {T}
    context = "Distributed electrostatic diagnostics"
    _pencil_es_agreement(model, species, context)
    return _pencil_es_diagnostics(model, species, context)
end

function _pencil_es_diagnostics(model::DistributedElectrostaticPIC{T}, species, context) where {T}
    HybridPlasmaPIC._mpi_collective_stage(model.g.fft.comm, context, "particle ownership") do
        _pencil_owned_particles(species, model.g, model._layout)
    end
    charges = _pencil_pic_charges(model, species, context)
    grid_sum = _pencil_exact_scalar_sum(
        model.g.fft.comm,
        context,
        "grid charge preparation",
        "grid charge accumulation",
    ) do
        HybridPlasmaPIC._exact_float_sum(parent(model.rho))
    end
    kinetic = _pencil_exact_scalar_sum(
        model.g.fft.comm,
        context,
        "kinetic preparation",
        "kinetic accumulation",
    ) do
        HybridPlasmaPIC._kinetic_energy_rational(species)
    end
    local_momentum =
        HybridPlasmaPIC._mpi_collective_stage(model.g.fft.comm, context, "momentum preparation") do
            HybridPlasmaPIC._momentum_rational(species)
        end
    momentum = ntuple(3) do c
        _pencil_exact_scalar_sum(
            model.g.fft.comm,
            context,
            "momentum component serialization",
            "momentum component accumulation",
        ) do
            local_momentum[c]
        end
    end
    field = _pencil_exact_scalar_sum(
        model.g.fft.comm,
        context,
        "field energy preparation",
        "field energy accumulation",
    ) do
        HybridPlasmaPIC._field_energy_rational(
            map(parent, model.E),
            (),
            zero(_PencilCharge),
            model.g.dx,
        )
    end
    count = _pencil_exact_scalar_sum(
        model.g.fft.comm,
        context,
        "particle count preparation",
        "particle count accumulation",
    ) do
        sum((BigInt(length(ps.weight)) for ps in species); init = BigInt(0)) // BigInt(1)
    end
    return HybridPlasmaPIC._mpi_collective_stage(
        model.g.fft.comm,
        context,
        "diagnostic publication",
    ) do
        Q = HybridPlasmaPIC._exact_rational
        cell_volume = prod(Q, model.g.dx)
        declared_volume, grid_volume = prod(Q, model.g.L), prod(BigInt, model.g.n) * cell_volume
        grid_charge = grid_sum * cell_volume
        physical_compensator = model.neutrality === :neutralize ? -charges.net : zero(_PencilCharge)
        (
            time = model.time[],
            step = model.step[],
            particle_count = numerator(count),
            particle_charge = charges.particle,
            background_charge = charges.background,
            physical_neutrality_residual = charges.net,
            physical_policy_compensator = physical_compensator,
            deposited_grid_charge = grid_charge,
            grid_dc_compensator = -grid_charge,
            declared_volume = declared_volume,
            stored_grid_volume = grid_volume,
            background_volume_discrepancy = Q(model.background_charge) *
                                            (grid_volume - declared_volume),
            deposition_discrepancy = grid_charge - Q(model.background_charge) * grid_volume -
                                     charges.particle,
            kinetic = HybridPlasmaPIC._from_exact(T, kinetic),
            field = HybridPlasmaPIC._from_exact(T, field),
            total = HybridPlasmaPIC._from_exact(T, kinetic + field),
            momentum = map(value -> HybridPlasmaPIC._from_exact(T, value), momentum),
            velocity_time_offset = model.primed[] ? -model.last_dt[] / 2 : zero(T),
        )
    end
end
