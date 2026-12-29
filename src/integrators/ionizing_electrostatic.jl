const _IonizingESQ = Rational{BigInt}
include("ionizing_es_impact_recoil.jl")
include("ionizing_es_maxwellian_target.jl")
include("ionizing_es_cell_reservoir.jl")
include("ionizing_es_cell_maxwellian.jl")

const _IonizingESProductUse{T} = @NamedTuple{product::Int, before::NTuple{3,T}, after::NTuple{3,T}}
const _IonizingESLocalProductUse{D,T} =
    @NamedTuple{product::Int, before::NTuple{3,T}, after::NTuple{3,T}, position::NTuple{D,T}}

const _IonizingESResidenceProductUse{D,T} = @NamedTuple{
    product::Int,
    before::NTuple{3,T},
    after::NTuple{3,T},
    position::NTuple{D,T},
    sample::_IonizationResidenceSample{T},
}

mutable struct _IonizingESProductStock{T,U}
    const residence_budget::Int
    available::Vector{_IonizingESQ}
    uses::Vector{U}
    last_bath_work::_IonizingESQ
    bath_work::_IonizingESQ
end

const _IonizingESExchange = @NamedTuple{
    events::Int,
    neutral::_IonizingESQ,
    binding::_IonizingESQ,
    kinetic_loss::_IonizingESQ,
    birth_phase_energy::_IonizingESQ,
    field_rounding::_IonizingESQ,
    recoil::NTuple{3,_IonizingESQ},
    birth_phase_momentum::NTuple{3,_IonizingESQ},
}

function _zero_ionizing_es_exchange()
    z = zero(_IonizingESQ)
    return (
        events = 0,
        neutral = z,
        binding = z,
        kinetic_loss = z,
        birth_phase_energy = z,
        field_rounding = z,
        recoil = (z, z, z),
        birth_phase_momentum = (z, z, z),
    )
end

function _add_ionizing_es_exchange(a::_IonizingESExchange, b::_IonizingESExchange)
    return (
        events = Base.checked_add(a.events, b.events),
        neutral = a.neutral + b.neutral,
        binding = a.binding + b.binding,
        kinetic_loss = a.kinetic_loss + b.kinetic_loss,
        birth_phase_energy = a.birth_phase_energy + b.birth_phase_energy,
        field_rounding = a.field_rounding + b.field_rounding,
        recoil = map(+, a.recoil, b.recoil),
        birth_phase_momentum = map(+, a.birth_phase_momentum, b.birth_phase_momentum),
    )
end

mutable struct _IonizingESStreamHistory
    const targets::Vector{Int}
    const used::Vector{_IonizingESQ}
    const last_used::Vector{_IonizingESQ}
    last_bath_work::_IonizingESQ
    bath_work::_IonizingESQ
end

function _ionizing_es_stream_history(n)
    z = zero(_IonizingESQ)
    return _IonizingESStreamHistory(Int[], fill(z, n), fill(z, n), z, z)
end

const _IonizingESCellRow{T} = @NamedTuple{inventory::T, velocity::NTuple{3,T}}

mutable struct _IonizingESCellStock{T}
    const rows::Vector{_IonizingESCellRow{T}}
    const reservoir::Union{Nothing,_IonizingESCellReservoir{T}}
    batch_rng_before::Union{Nothing,Random.Xoshiro}
    witnesses::Vector{_IonizationCellWitness{T}}

    function _IonizingESCellStock(
        rows::Vector{_IonizingESCellRow{T}},
        reservoir::Union{Nothing,_IonizingESCellReservoir{T}},
        batch_rng_before::Union{Nothing,Random.Xoshiro},
        witnesses::Vector{_IonizationCellWitness{T}},
    ) where {T}
        return new{T}(rows, reservoir, batch_rng_before, witnesses)
    end
end

Base.length(stock::_IonizingESCellStock) = length(stock.rows)
Base.getindex(stock::_IonizingESCellStock, j::Int) = stock.rows[j]

_ionizing_es_cell_has_supply(stock) = false
_ionizing_es_cell_has_supply(stock::_IonizingESCellStock) =
    stock.reservoir !== nothing && stock.reservoir.supply !== nothing
_ionizing_es_cell_redistribution(stock) = false
_ionizing_es_cell_redistribution(stock::_IonizingESCellStock) =
    stock.reservoir !== nothing &&
    (stock.reservoir.supply !== nothing || stock.reservoir.transport !== nothing)

const _IonizingESElasticExchange =
    @NamedTuple{bath_energy::_IonizingESQ, bath_momentum::NTuple{3,_IonizingESQ}}

function _zero_ionizing_es_elastic_exchange()
    z = zero(_IonizingESQ)
    return (bath_energy = z, bath_momentum = (z, z, z))
end

mutable struct _IonizingESElasticNeutral{T}
    const nσ::T
    const mass::T
    const velocity::NTuple{3,T}
    const rng::Random.Xoshiro
    const candidate_rng::Random.Xoshiro
    last::_IonizingESElasticExchange
    total::_IonizingESElasticExchange

    function _IonizingESElasticNeutral(
        nσ::T,
        mass::T,
        velocity::NTuple{3,T},
        rng::Random.Xoshiro,
    ) where {T}
        empty = _zero_ionizing_es_elastic_exchange()
        return new{T}(nσ, mass, velocity, deepcopy(rng), deepcopy(rng), empty, empty)
    end
end

mutable struct _IonizingESRecoilNeutral{T}
    const nσ::T
    const mass::T
    const velocity::NTuple{3,T}
    const inventory::_IonizingESQ
    const cross_section::T
    const thermal_energy::_IonizingESQ
    const rng::Random.Xoshiro
    const candidate_rng::Random.Xoshiro
    last::_IonizingESElasticExchange
    total::_IonizingESElasticExchange

    function _IonizingESRecoilNeutral(
        nσ::T,
        mass::T,
        velocity::NTuple{3,T},
        inventory::_IonizingESQ,
        cross_section::T,
        thermal_energy::_IonizingESQ,
        rng::Random.Xoshiro,
    ) where {T}
        empty = _zero_ionizing_es_elastic_exchange()
        return new{T}(
            nσ,
            mass,
            velocity,
            inventory,
            cross_section,
            thermal_energy,
            deepcopy(rng),
            deepcopy(rng),
            empty,
            empty,
        )
    end
end

# Scalar Xoshiro draws use the four recurrence words. The fifth word
# belongs to the split generator and cannot separate two reaction channels.
_ionizing_es_recurrence(rng::Random.Xoshiro) = (rng.s0, rng.s1, rng.s2, rng.s3)

function _ionizing_es_validate_streams(ionization, elastic, recombination)
    key = _ionizing_es_recurrence(ionization)
    if elastic !== nothing && key == _ionizing_es_recurrence(elastic)
        throw(
            ArgumentError(
                "elastic and ionization channels require different Xoshiro starting states",
            ),
        )
    end
    if recombination !== nothing
        other = _ionizing_es_recurrence(recombination)
        other != key && (elastic === nothing || other != _ionizing_es_recurrence(elastic)) ||
            throw(ArgumentError("recombination requires a distinct RNG starting state"))
    end
    return nothing
end

function _ionizing_es_elastic_setup(::Type{T}, config, lengths) where {T}
    config === nothing && return nothing
    config isa NamedTuple &&
        all(k -> hasproperty(config, k), (:mass, :velocity, :rng)) &&
        config.mass isa Real &&
        config.rng isa Random.Xoshiro ||
        throw(ArgumentError("elastic_neutral requires mass, velocity and a Xoshiro rng"))
    prescribed = length(config) == 4 && hasproperty(config, :nσ) && config.nσ isa Real
    recoiling =
        length(config) == 6 && all(
            k -> hasproperty(config, k) && getproperty(config, k) isa Real,
            (:inventory, :cross_section, :thermal_energy),
        )
    prescribed ||
        recoiling ||
        throw(
            ArgumentError(
                "elastic_neutral requires nσ or inventory, cross_section and thermal_energy",
            ),
        )
    mass = _require_finite_positive_real("elastic neutral mass", config.mass, T)
    velocity = _ionizing_es_neutral_velocity(T, config.velocity)
    rng = config.rng
    _validate_collisional_rng(rng)
    if prescribed
        nσ = _require_finite_positive_real("elastic neutral nσ", config.nσ, T)
        return _IonizingESElasticNeutral(nσ, mass, velocity, rng)
    end
    stock = _require_finite_positive_real("elastic neutral inventory", config.inventory, T)
    cross_section =
        _require_finite_positive_real("elastic neutral cross_section", config.cross_section, T)
    thermal =
        _require_finite_nonnegative_real("elastic neutral thermal_energy", config.thermal_energy, T)
    config.thermal_energy >= 0 && (iszero(config.thermal_energy) || thermal > 0) ||
        throw(ArgumentError("positive elastic thermal energy must survive grid conversion"))
    Q = _exact_rational
    rate = _from_exact(T, Q(stock) * Q(cross_section) / prod(Q, lengths))
    isfinite(rate) && rate > 0 ||
        throw(ArgumentError("elastic neutral density times cross section must be represented"))
    bath = _IonizingESRecoilNeutral(rate, mass, velocity, Q(stock), cross_section, Q(thermal), rng)
    _ionizing_es_recoil_parameters(bath, bath.total)
    return bath
end

_ionizing_es_elastic_configuration(elastic::_IonizingESElasticNeutral) =
    (nσ = elastic.nσ, mass = elastic.mass, velocity = elastic.velocity)
_ionizing_es_elastic_configuration(elastic::_IonizingESRecoilNeutral) = (
    inventory = elastic.inventory,
    cross_section = elastic.cross_section,
    mass = elastic.mass,
    velocity = elastic.velocity,
    thermal_energy = elastic.thermal_energy,
    nσ = elastic.nσ,
)

function _ionizing_es_recoil_state(elastic::_IonizingESRecoilNeutral, exchange)
    Q = _exact_rational
    mass = Q(elastic.mass) * elastic.inventory
    initial_velocity = map(Q, elastic.velocity)
    momentum = map((v, p) -> mass * v + p, initial_velocity, exchange.bath_momentum)
    energy = elastic.thermal_energy + mass * sum(abs2, initial_velocity) / 2 + exchange.bath_energy
    bulk_energy = sum(abs2, momentum) / (2 * mass)
    thermal_energy = energy - bulk_energy
    thermal_energy >= 0 ||
        throw(ArgumentError("elastic encounter batch exceeds the neutral reservoir thermal energy"))
    return (; mass, momentum, energy, bulk_energy, thermal_energy)
end

function _ionizing_es_recoil_parameters(elastic::_IonizingESRecoilNeutral{T}, exchange) where {T}
    state = _ionizing_es_recoil_state(elastic, exchange)
    drift = map(state.momentum) do component
        value = _from_exact(T, component / state.mass)
        isfinite(value) && (iszero(component) || !iszero(value)) ||
            throw(ArgumentError("elastic neutral bulk velocity must remain represented"))
        value
    end
    thermal = _sqrt_from_exact(T, 2 * state.thermal_energy / (3 * state.mass))
    isfinite(thermal) && (iszero(state.thermal_energy) || thermal > 0) ||
        throw(ArgumentError("elastic neutral thermal speed must remain represented"))
    return (; state, drift, thermal)
end

_ionizing_es_previous_elastic(total, last) = (
    bath_energy = total.bath_energy - last.bath_energy,
    bath_momentum = map(-, total.bath_momentum, last.bath_momentum),
)

_ionizing_es_cold_elastic_drift(elastic::_IonizingESElasticNeutral, last, total) = elastic.velocity
function _ionizing_es_cold_elastic_drift(elastic::_IonizingESRecoilNeutral, last, total)
    _ionizing_es_recoil_parameters(elastic, total)
    previous = _ionizing_es_previous_elastic(total, last)
    opening = _ionizing_es_recoil_parameters(elastic, previous)
    return iszero(opening.thermal) ? opening.drift : nothing
end

"""
    IonizingElectrostaticPIC(g, species; neutral_inventory=nothing, cross_section, E_iz, rng,
                             shape=CIC(), neutral_cell_baths=nothing,
                             neutral_cell_bath_transport=nothing,
                             neutral_velocity=(0,0,0), neutral_streams=nothing,
                             neutral_cells=nothing,
                             neutral_cell_supply=nothing, neutral_cell_exhaust=nothing,
                             neutral_cell_transport=nothing,
                             elastic_neutral=nothing, recombination=nothing,
                             reuse_products=false, residence_budget=nothing,
                             impact_recoil=nothing, neutral_thermal_energy=nothing,
                             neutral_feed=nothing, neutral_exhaust=nothing)

Periodic nonrelativistic electrostatic PIC with electron-impact ionization and a
finite neutral reservoir. The periodic `shape` also governs newborn priming.
Supply `neutral_streams` as a tuple
of `(fraction=..., velocity=(...))` entries to resolve finite velocity dispersion
with independently depleting streams. Fractions are normalized to the total
inventory. Without streams, use the single cold bulk velocity.
Give `neutral_cells` as one `(inventory=..., velocity=(...))` row per
periodic cell in place of `neutral_inventory`. Each row is a prescribed cold
stock available to primaries at their represented closing positions.
Optional `neutral_cell_exhaust` supplies one constant frequency, piecewise-linear
`(times, rates)` schedule, or `nothing` per cell. The post-reaction drain uses
the integrated frequency over the exact accumulated accepted step durations.
Optional `neutral_cell_supply` takes the same entry shapes, with rates in
neutral weight per cell per unit time. The integrated supply enters at the
cell's prescribed velocity before post-drift ionization and exhaust.
Set `neutral_cell_transport=:ballistic_periodic` to translate the accepted
cell stock before supply. All cells must share the same prescribed velocity.
With `reuse_products=true` and zero external inventory, the available
ballistic products of unequal-weight recombination supply a spatially mixed
target distribution. Use `reuse_products=:cell_local` to sample those
products in each primary's periodic cell at the opening of the post-drift
ionization source. Use `reuse_products=:ballistic_residence` with a positive
`residence_budget` to integrate older donor trajectories over the source
interval with the surviving primary's source position and velocity held
fixed. Products enter the available stock after their birth step.
An optional `elastic_neutral=(nσ, mass, velocity, rng)` configuration applies
cold elastic electron scattering against a separate prescribed reservoir before
ionization. Supply a named tuple and an independent `Random.Xoshiro`.
Alternatively give `elastic_neutral=(inventory, cross_section, mass, velocity,
thermal_energy, rng)` to evolve the elastic bath's momentum and thermal
energy from the measured electron exchange. It samples a Maxwellian at
the incoming bath state and updates the bath after the full elastic batch.
Supply `recombination=(rate, weight, rng)` for cell-local neutral formation
after elastic scattering and before ionization. Both populations must have
the specified common macro weight. The source owns a separate Xoshiro stream,
records neutral momentum and energy, and accounts for the radiated energy.
With `recombination=(rate, policy=:unequal_weight, rng, neutral_transport=:ballistic)`,
the solver also retains exact periodic positions and velocities of the produced
neutral markers.
Weights count particles in the solver's normalized units. The two ordered `Vector`-backed
populations have opposite charges and initially globally distinct positive ids.
`cross_section` is a nonnegative constant area or a table
`(energy=(...), cross_section=(...), above_table=:hold)` interpolated in the
electron's relative kinetic energy. Use `:hold` for the last area above the
table or `:zero` to disable ionization there. The area is zero below the first
knot. The strictly increasing represented energy knots and the areas are
nonnegative. `E_iz` is the independent nonnegative binding energy per event,
and `rng` is a detached `Random.Xoshiro`. Call `init!` with physical initial
velocities.

The field-first split samples from the electron's new-position carried-half
velocity relative to each available target using density at the start of the batch.
Each accepted event consumes its actual macro weight. An overdraw rejects the whole
step including its random draws, so the caller can try a shorter interval.
Co-located opposite-charge newborns inherit the selected target velocity by default.
`impact_recoil=(neutral_mass=..., electron_fraction=...)` selects a finite-mass
three-body event for a single cold target or finite neutral streams. The
neutral mass must equal the represented sum of the two product masses. The
threshold and any cross-section table use the selected stream's center-of-mass
energy.
A finite nonnegative `neutral_thermal_energy` turns the single target into an
evolving Maxwellian bath with positive `neutral_inventory`, initial bulk
velocity `neutral_velocity` and that initial total internal kinetic energy.
Each primary samples its own target from the bath moments frozen at the
source opening. Births take the sampled velocity, and the exact mass, momentum
and lab energy of those targets leave the bath. A batch that would leave
negative thermal energy rejects the whole step. The bath cannot be combined
with `neutral_streams`, `impact_recoil`, `recombination` or product reuse.
Use `neutral_cell_baths` in place of the homogeneous reservoir to supply
independent `(inventory, velocity, thermal_energy)` rows for D1–3 periodic
cells. Set `neutral_cell_bath_transport=:ballistic_moments` to transport
those neutral moments by periodic overlaps before the reaction. Each primary
samples from its post-drift cell and its target leaves the same cell.
A positive `neutral_exhaust` frequency or a piecewise-linear `(times, rates)`
schedule removes a homogeneous fraction of the Maxwellian stock after the
reaction. The exact backward-Euler residence fraction uses the integrated
frequency between the two represented source times. Removed neutral weight,
lab momentum and lab kinetic energy have their own receipts.

With `neutral_feed=(rate=..., velocity=..., thermal_energy_per_neutral=...)`,
external neutral weight and its exact moments mix into the Maxwellian bath
over each accepted represented clock interval, before sampling the next
batch. Use a positive constant rate or a piecewise-linear
`rate=(times=..., rates=...)` that supplies weight between its first and last
knots. Set initial inventory and thermal energy to zero to start empty.
After redeposition they are back-primed into the carried velocity phase from the
actual endpoint field, before publication. The source is a first-order split.
"""
mutable struct IonizingElectrostaticPIC{
    D,
    T,
    S<:ElectrostaticPIC{D,T},
    P,
    R,
    E,
    C,
    X,
    F<:Union{Nothing,_IonizingESProductStock{T}},
    I<:Union{Nothing,_IonizingESImpactRecoil{T}},
    B<:Union{Nothing,_IonizingESMaxwellBath{T},_IonizingESCellMaxwellBath{T}},
}
    const inner::S
    const species::Vector{_ElectrostaticHostParticle{D,T}}
    const factors::NTuple{2,Tuple{T,T}}
    const initial_neutral::_IonizingESQ
    const cross_section::C
    const E_iz::T
    const neutral_velocity::NTuple{3,T}
    const neutral_streams::P
    stream_history::R
    const elastic::E
    const recombination::X
    const product_stock::F
    const impact_recoil::I
    const thermal_bath::B
    const rng::Random.Xoshiro
    const candidate_rng::Random.Xoshiro
    const busy::Threads.Atomic{Bool}
    initialized::Bool
    time::T
    step::Int
    initial_counts::NTuple{2,Int}
    initial_nextid::UInt64
    nextid::UInt64
    last::_IonizingESExchange
    total::_IonizingESExchange
    exact_subnormal_rate::Bool
    exact_ionization_depth::Bool
    resolved_thermal_drift::Bool
    exact_elastic_depth::Bool
    # A restored receipt can predate the use of both incident velocities.
    rounded_elastic_difference::Bool

    function IonizingElectrostaticPIC(
        inner::S,
        species::Vector{_ElectrostaticHostParticle{D,T}},
        factors::NTuple{2,Tuple{T,T}},
        initial_neutral::_IonizingESQ,
        cross_section::C,
        E_iz::T,
        neutral_velocity::NTuple{3,T},
        neutral_streams::P,
        stream_history::R,
        elastic::E,
        recombination::X,
        product_stock::F,
        impact_recoil::I,
        thermal_bath::B,
        rng::Random.Xoshiro,
        initial_counts::NTuple{2,Int},
        initial_nextid::UInt64,
    ) where {
        D,
        T,
        S<:ElectrostaticPIC{D,T},
        P,
        R,
        E,
        C,
        X,
        F<:Union{Nothing,_IonizingESProductStock{T}},
        I<:Union{Nothing,_IonizingESImpactRecoil{T}},
        B<:Union{Nothing,_IonizingESMaxwellBath{T},_IonizingESCellMaxwellBath{T}},
    }
        empty = _zero_ionizing_es_exchange()
        return new{D,T,S,P,R,E,C,X,F,I,B}(
            inner,
            species,
            factors,
            initial_neutral,
            cross_section,
            E_iz,
            neutral_velocity,
            neutral_streams,
            stream_history,
            elastic,
            recombination,
            product_stock,
            impact_recoil,
            thermal_bath,
            deepcopy(rng),
            deepcopy(rng),
            Threads.Atomic{Bool}(false),
            false,
            zero(T),
            0,
            initial_counts,
            initial_nextid,
            initial_nextid,
            empty,
            empty,
            false,
            false,
            false,
            false,
            false,
        )
    end
end

include("ionizing_es_recombination.jl")

struct _IonizingESTabulatedSection{C,L}
    configuration::C
    law::L
    active::Bool
end

_ionizing_es_cross_section(::Type{T}, section::Real) where {T} =
    _require_finite_nonnegative_real("cross_section", section, T)

function _ionizing_es_table_values(::Type{T}, name, values) where {T}
    return map(Tuple(values)) do value
        value isa Real && isfinite(value) && _stored_nonnegative(value) ||
            throw(ArgumentError("$name knots must be finite nonnegative reals"))
        stored = _require_finite_nonnegative_real(name, value, T)
        if _particle_stored_zero(stored)
            _particle_stored_zero(value) ||
                throw(ArgumentError("positive $name knots must survive precision conversion"))
            return zero(T)
        end
        return stored
    end
end

function _ionizing_es_cross_section(::Type{T}, table) where {T}
    table isa NamedTuple &&
        length(table) == 3 &&
        all(key -> haskey(table, key), (:energy, :cross_section, :above_table)) || throw(
        ArgumentError(
            "cross_section must be a real area or an energy, cross_section, above_table table",
        ),
    )
    energy, areas, policy = table.energy, table.cross_section, table.above_table
    energy isa Union{Tuple,AbstractVector} &&
        areas isa Union{Tuple,AbstractVector} &&
        length(energy) == length(areas) &&
        length(energy) >= 2 || throw(
        ArgumentError(
            "cross_section table requires equal energy and area sequences with at least two knots",
        ),
    )
    (policy === :hold || policy === :zero) ||
        throw(ArgumentError("cross_section above_table must be :hold or :zero"))
    energy = _ionizing_es_table_values(T, "cross_section energy", energy)
    areas = _ionizing_es_table_values(T, "cross_section area", areas)
    all(k -> energy[k-1] < energy[k], 2:length(energy)) || throw(
        ArgumentError("cross_section energy knots must be strictly increasing at grid precision"),
    )
    configuration = (energy = energy, cross_section = areas, above_table = policy)
    Q = _exact_rational
    law = (energy = map(Q, energy), cross_section = map(Q, areas), above_table = policy)
    return _IonizingESTabulatedSection(configuration, law, any(!iszero, areas))
end

_ionizing_es_has_cross_section(section::Real) = !iszero(section)
_ionizing_es_has_cross_section(section::_IonizingESTabulatedSection) = section.active
_ionizing_es_cross_section_config(section::Real) = section
_ionizing_es_cross_section_config(section::_IonizingESTabulatedSection) = section.configuration

function _ionizing_es_neutral_velocity(::Type{T}, velocity) where {T}
    velocity isa Tuple && length(velocity) == 3 && all(v -> v isa Real, velocity) ||
        throw(ArgumentError("neutral velocity must have three real components"))
    return ntuple(Val(3)) do c
        v = _require_finite_real("neutral velocity", velocity[c], T)
        iszero(v) &&
            !iszero(velocity[c]) &&
            throw(ArgumentError("nonzero neutral velocities must survive precision conversion"))
        return iszero(v) ? zero(T) : v
    end
end

function _ionizing_es_neutral_streams(::Type{T}, streams) where {T}
    streams === nothing && return nothing
    streams isa Tuple && !isempty(streams) ||
        throw(ArgumentError("neutral_streams must be a nonempty tuple"))
    rows = map(streams) do row
        row isa NamedTuple && keys(row) == (:fraction, :velocity) && row.fraction isa Real ||
            throw(ArgumentError("each neutral stream needs a fraction and a velocity"))
        fraction = _require_finite_positive_real("neutral stream fraction", row.fraction, T)
        velocity = _ionizing_es_neutral_velocity(T, row.velocity)
        return (fraction = _exact_rational(fraction), velocity = velocity)
    end
    length(Set(row.velocity for row in rows)) == length(rows) ||
        throw(ArgumentError("neutral streams must have distinct represented velocities"))
    normalizer = sum(row -> row.fraction, rows)
    return map(row -> (fraction = row.fraction / normalizer, velocity = row.velocity), rows)
end

function _ionizing_es_cell_values(g, values, count, owner)
    values isa Union{Tuple,AbstractArray} ||
        throw(ArgumentError("$owner requires a tuple, vector or grid-shaped array"))
    values isa AbstractArray && Base.require_one_based_indexing(values)
    valid_shape =
        values isa Union{Tuple,AbstractVector} ? length(values) == count : size(values) == g.n
    valid_shape || throw(ArgumentError("$owner requires one entry per periodic grid cell"))
    return values isa AbstractArray ? (values[I] for I in CartesianIndices(values)) : values
end

function _ionizing_es_cell_stock(
    g::FourierGrid{D,T},
    cells,
    supply_spec,
    exhaust_spec,
    transport_spec,
) where {D,T}
    if cells === nothing
        transport_spec === nothing ||
            throw(ArgumentError("neutral_cell_transport requires neutral_cells"))
        supply_spec === nothing ||
            throw(ArgumentError("neutral_cell_supply requires neutral_cells"))
        exhaust_spec === nothing ||
            throw(ArgumentError("neutral_cell_exhaust requires neutral_cells"))
        return nothing
    end
    count = foldl(Base.checked_mul, g.n; init = 1)
    ordered = _ionizing_es_cell_values(g, cells, count, "neutral_cells")
    rows = _IonizingESCellRow{T}[]
    sizehint!(rows, count)
    for row in ordered
        row isa NamedTuple && keys(row) == (:inventory, :velocity) && row.inventory isa Real ||
            throw(ArgumentError("each neutral cell needs an inventory and a velocity"))
        inventory = _require_finite_nonnegative_real("neutral cell inventory", row.inventory, T)
        (iszero(row.inventory) || !iszero(inventory)) ||
            throw(ArgumentError("positive neutral cell inventory must survive conversion"))
        velocity = _ionizing_es_neutral_velocity(T, row.velocity)
        push!(rows, (inventory = inventory, velocity = velocity))
    end
    reservoir = _ionizing_es_cell_reservoir(g, rows, supply_spec, exhaust_spec, transport_spec)
    return _IonizingESCellStock(rows, reservoir, nothing, _IonizationCellWitness{T}[])
end

function _ionizing_es_population_types(species, grid::FourierGrid{D,T}) where {D,T}
    _espic_validate_collection_type(species, grid)
    length(species) == 2 ||
        throw(ArgumentError("ionizing ES requires electron and ion populations"))
    all(ps -> ps isa _ElectrostaticHostParticle{D,T}, species) ||
        throw(ArgumentError("ionizing ES growth requires ordinary Vector particle storage"))
    return nothing
end

function _ionizing_es_factors(species)
    e, i = species
    e.q < 0 && i.q == -e.q ||
        throw(ArgumentError("ionizing ES requires opposite electron and ion charges"))
    return ((e.q, e.m), (i.q, i.m))
end

# Merge two increasing lists. A strictly increasing merged sequence proves that
# every ID is positive and unique without storing them. Return the largest ID,
# zero for empty lists, or nothing when the order does not decide.
function _ionizing_es_increasing_ids(a, b)
    previous = zero(UInt64)
    i, j = firstindex(a), firstindex(b)
    while i <= lastindex(a) || j <= lastindex(b)
        if j > lastindex(b) || (i <= lastindex(a) && a[i] <= b[j])
            id = a[i]
            i += 1
        else
            id = b[j]
            j += 1
        end
        id > previous || return nothing
        previous = id
    end
    return previous
end

function _ionizing_es_first_id(eids, iids)
    # The step repeats this check, so the usual ordered seeds avoid a set.
    last_id = _ionizing_es_increasing_ids(eids, iids)
    last_id === nothing || last_id == typemax(UInt64) || return last_id + one(UInt64)
    ids = Set{UInt64}()
    high = zero(UInt64)
    for list in (eids, iids), id in list
        0 < id < typemax(UInt64) && !(id in ids) ||
            throw(ArgumentError("ionizing ES initial ids must be positive, unique and reservable"))
        push!(ids, id)
        high = max(high, id)
    end
    return high + one(UInt64)
end

function IonizingElectrostaticPIC(
    g::FourierGrid{D,T},
    species::AbstractVector;
    neutral_inventory::Union{Nothing,Real} = nothing,
    shape = CIC(),
    cross_section,
    E_iz::Real,
    rng::Random.Xoshiro,
    neutral_velocity::NTuple{3,<:Real} = ntuple(_ -> zero(T), 3),
    neutral_streams = nothing,
    neutral_cells = nothing,
    neutral_cell_supply = nothing,
    neutral_cell_exhaust = nothing,
    neutral_cell_transport = nothing,
    neutral_cell_baths = nothing,
    neutral_cell_bath_transport = nothing,
    elastic_neutral = nothing,
    recombination = nothing,
    reuse_products::Union{Bool,Symbol} = false,
    residence_budget = nothing,
    impact_recoil = nothing,
    neutral_thermal_energy = nothing,
    neutral_feed = nothing,
    neutral_exhaust = nothing,
) where {D,T}
    _validate_collisional_espic_mode()
    cell_stock = _ionizing_es_cell_stock(
        g,
        neutral_cells,
        neutral_cell_supply,
        neutral_cell_exhaust,
        neutral_cell_transport,
    )
    (cell_stock === nothing || neutral_cell_baths === nothing) ||
        throw(ArgumentError("choose neutral_cells or neutral_cell_baths"))
    cell_resolved = cell_stock !== nothing || neutral_cell_baths !== nothing
    if !cell_resolved
        neutral_inventory !== nothing || throw(UndefKeywordError(:neutral_inventory))
    else
        neutral_inventory === nothing &&
            neutral_streams === nothing &&
            all(iszero, neutral_velocity) &&
            elastic_neutral === nothing &&
            recombination === nothing &&
            reuse_products === false &&
            residence_budget === nothing &&
            impact_recoil === nothing &&
            neutral_thermal_energy === nothing &&
            neutral_feed === nothing &&
            neutral_exhaust === nothing || throw(
            ArgumentError("a cell-resolved neutral reservoir requires its own reaction source"),
        )
    end
    _ionizing_es_population_types(species, g)
    populations = Vector{_ElectrostaticHostParticle{D,T}}(species)
    inner = ElectrostaticPIC(g, populations; shape)
    factors = _ionizing_es_factors(populations)
    cell_bath =
        _ionizing_es_cell_maxwell_setup(g, neutral_cell_baths, factors, neutral_cell_bath_transport)
    neutral =
        neutral_inventory === nothing ? zero(T) :
        _require_finite_nonnegative_real("neutral_inventory", neutral_inventory, T)
    σ = _ionizing_es_cross_section(T, cross_section)
    binding = _require_finite_nonnegative_real("E_iz", E_iz, T)
    (neutral_inventory === nothing || iszero(neutral_inventory) || !iszero(neutral)) &&
        (!(cross_section isa Real) || iszero(cross_section) || !iszero(σ)) &&
        (iszero(E_iz) || !iszero(binding)) ||
        throw(ArgumentError("positive ionization inputs must survive conversion"))
    drift = _ionizing_es_neutral_velocity(T, neutral_velocity)
    streams = cell_stock === nothing ? _ionizing_es_neutral_streams(T, neutral_streams) : cell_stock
    streams !== nothing &&
        any(!iszero, drift) &&
        throw(ArgumentError("use neutral_streams or neutral_velocity for the target distribution"))
    history = streams === nothing ? nothing : _ionizing_es_stream_history(length(streams))
    impact_recoil === nothing ||
        (
            elastic_neutral === nothing &&
            recombination === nothing &&
            reuse_products === false &&
            residence_budget === nothing
        ) ||
        throw(ArgumentError("finite-mass impact requires its own reaction source"))
    neutral_thermal_energy === nothing ||
        (
            neutral_streams === nothing &&
            impact_recoil === nothing &&
            recombination === nothing &&
            reuse_products === false &&
            residence_budget === nothing
        ) ||
        throw(ArgumentError("a Maxwellian ionization bath requires its own reaction source"))
    thermal_bath =
        cell_bath === nothing ?
        _ionizing_es_maxwell_setup(
            T,
            neutral_thermal_energy,
            neutral,
            neutral_feed,
            neutral_exhaust,
        ) : cell_bath
    impact = _ionizing_es_impact_setup(T, impact_recoil, drift, factors)
    _validate_collisional_rng(rng)
    elastic = _ionizing_es_elastic_setup(T, elastic_neutral, g.L)
    removal = _ionizing_es_recombination_setup(T, recombination, populations)
    product_stock = _ionizing_es_product_stock(
        g,
        reuse_products,
        removal,
        neutral,
        drift,
        streams,
        residence_budget,
    )
    counts = (nparticles(populations[1]), nparticles(populations[2]))
    if elastic isa _IonizingESRecoilNeutral
        electron_mass = factors[1][2]
        min(elastic.mass, electron_mass) / max(elastic.mass, electron_mass) > 0 ||
            throw(ArgumentError("elastic electron–neutral mass fractions must remain represented"))
    end
    firstid = _ionizing_es_first_id(populations[1].id, populations[2].id)
    initial_neutral = if cell_bath !== nothing
        sum(row -> row.inventory, cell_bath.rows)
    elseif cell_stock !== nothing
        sum(row -> _exact_rational(row.inventory), cell_stock.rows)
    else
        _exact_rational(neutral)
    end
    st = IonizingElectrostaticPIC(
        inner,
        populations,
        factors,
        initial_neutral,
        σ,
        binding,
        drift,
        streams,
        history,
        elastic,
        removal,
        product_stock,
        impact,
        thermal_bath,
        rng,
        counts,
        firstid,
    )
    if thermal_bath isa _IonizingESMaxwellBath && !iszero(neutral)
        state = _ionizing_es_maxwell_state(st, thermal_bath, thermal_bath.total_debit, zero(T))
        _ionizing_es_maxwell_parameters(T, state)
    end
    _ionizing_es_validate_binding(st, species)
    return st
end

_ionizing_es_moving(st::IonizingElectrostaticPIC) = any(!iszero, st.neutral_velocity)

function _ionizing_es_acquire!(st::IonizingElectrostaticPIC)
    Threads.atomic_cas!(st.busy, false, true) &&
        throw(ArgumentError("ionizing ES already has an active operation"))
    return nothing
end

function _ionizing_es_validate_binding(st::IonizingElectrostaticPIC, species; values = true)
    es = st.inner
    _validate_collisional_espic_mode()
    bath = st.thermal_bath
    if bath isa _IonizingESMaxwellBath
        bath.feed === nothing || _ionizing_es_validate_rate(st, bath.feed.rate)
        _ionizing_es_validate_rate(st, bath.exhaust)
    end
    stock = st.neutral_streams
    if stock isa _IonizingESCellStock && stock.reservoir !== nothing
        reservoir = stock.reservoir
        _ionizing_es_validate_rates(st, reservoir.supply, reservoir.bound_supply)
        _ionizing_es_validate_rates(st, reservoir.exhaust, reservoir.bound_exhaust)
    end
    all(isfinite, st.neutral_velocity) || throw(ArgumentError("neutral velocity must be finite"))
    _ionizing_es_population_types(species, es.g)
    all(a -> species[a] === st.species[a], 1:2) ||
        throw(ArgumentError("ionizing ES owns the original ordered populations"))
    _espic_validate_owner_types(_espic_collection(es), st.species)
    _particle_sets_mightalias(st.species[1], st.species[2], _particle_backing_mightalias) &&
        throw(ArgumentError("ionizing ES growth requires independent population backing"))
    elastic = st.elastic
    if elastic !== nothing
        elastic.rng !== st.rng &&
            elastic.rng !== st.candidate_rng &&
            elastic.candidate_rng !== st.rng &&
            elastic.candidate_rng !== st.candidate_rng ||
            throw(ArgumentError("elastic and ionization RNG storage must be independent"))
        _validate_collisional_rng_pair(
            elastic.rng,
            elastic.candidate_rng,
            "ionizing ES elastic source",
        )
    end
    rec = st.recombination
    rec === nothing || _ionizing_es_recombination_rng(rec, st.rng, st.candidate_rng, elastic)
    if values
        _ionizing_es_factors(species) == st.factors ||
            throw(ArgumentError("ionizing ES charges and masses are fixed"))
        all(ps -> all(w -> isfinite(w) && w > 0, ps.weight), species) ||
            throw(ArgumentError("ionizing ES particle weights must be finite and positive"))
        charges = _espic_validate_species(es, st.species)
        iszero(charges.net) ||
            throw(ArgumentError("ionizing ES requires exact total charge neutrality"))
        if rec === nothing
            _ionizing_es_history(
                st.species[1],
                st.species[2],
                st.initial_counts,
                st.initial_nextid,
                st.nextid,
                st.total.events,
                st.total.neutral,
            )
        elseif rec isa _IonizingESPartialRecombination
            _ionizing_es_validate_partial_inventory(st, rec)
        else
            _ionizing_es_removed_history(
                st,
                st.species[1],
                st.species[2],
                st.initial_counts,
                st.initial_nextid,
                st.nextid,
                st.total.events,
                st.total.neutral,
                rec.events,
            )
            length(rec.events) == rec.total.events && 0 <= rec.last.events <= rec.total.events ||
                throw(ArgumentError("recombination exchanges differ from the removed-ID history"))
        end
        _validate_collisional_rng(st.rng)
        _ionizing_es_validate_streams(
            st.rng,
            elastic === nothing ? nothing : elastic.rng,
            rec === nothing ? nothing : rec.rng,
        )
    else
        _espic_validate_storage(es, st.species)
    end
    return nothing
end

function _ionizing_es_history(e, i, counts, first, next, events, neutral)
    ne, ni = counts
    (ne >= 0 && ni >= 0) || throw(ArgumentError("ionizing ES initial counts must be nonnegative"))
    next == _ionization_pairs_after(first, events) &&
        length(e.id) >= ne &&
        length(i.id) >= ni &&
        length(e.id) - ne == length(i.id) - ni == events ||
        throw(ArgumentError("ionizing ES counts or global id high-water mark differ"))
    initial_first = _ionizing_es_first_id(view(e.id, 1:ne), view(i.id, 1:ni))
    initial_first == first || throw(ArgumentError("ionizing ES seed id range changed"))
    for k = 1:events
        id = first + 2UInt64(k - 1)
        e.id[ne+k] == id &&
            i.id[ni+k] == id + one(UInt64) &&
            isequal(e.weight[ne+k], i.weight[ni+k]) ||
            throw(ArgumentError("ionizing ES birth pairs lost ids or equal macro weights"))
    end
    _exact_float_sum(view(e.weight, ne+1:length(e.weight))) == neutral ||
        throw(ArgumentError("ionizing ES neutral debit differs from actual newborn weights"))
    return nothing
end

# Recombination precedes ionization. Each surviving primary can add at most
# one electron, so at least half the closing electrons must be primaries.
function _ionizing_es_validate_batch(st, step, initial_counts, last, total, electrons)
    0 <= last.events <= min(total.events, electrons ÷ 2) && (
        iszero(total.events) ||
        (step > 0 && initial_counts[1] > 0 && _ionizing_es_has_cross_section(st.cross_section))
    ) || throw(ArgumentError("ionizing ES birth count exceeds the available primaries"))
    if step == 1 || last.events == total.events
        last == total ||
            throw(ArgumentError("ionizing ES has no earlier births to explain its totals"))
    elseif step < 8sizeof(Int)
        # Each electron can create at most one pair per step, and a newborn
        # cannot react until the next step. Before the last step the most
        # possible births are n₀(2^(step-1) - 1), even without removals.
        # Divide to avoid a product overflow. At larger steps one seed
        # already permits every count representable by Int.
        earlier = total.events - last.events
        cld(earlier, initial_counts[1]) < (1 << (step - 1)) ||
            throw(ArgumentError("ionizing ES earlier births exceed the available primaries"))
    end
    return nothing
end

function _ionizing_es_boundary(st::IonizingElectrostaticPIC)
    es = st.inner
    st.initialized && _espic_collection(es).initialized[] ||
        throw(ArgumentError("initialize ionizing ES before use"))
    _espic_require_bound_species(_espic_collection(es), st.species)
    _validate_ionizing_es_clock(st.time, st.step, es.primed[], es.last_dt[])
    _ionizing_es_validate_batch(
        st,
        st.step,
        st.initial_counts,
        st.last,
        st.total,
        nparticles(st.species[1]),
    )
    all(a -> all(isfinite, a), (es.E..., es.ne)) ||
        throw(ArgumentError("ionizing ES completed fields must be finite"))
    product_stock = st.product_stock
    cell_stock = st.neutral_streams
    local_supply = _ionizing_es_cell_has_supply(cell_stock)
    if product_stock === nothing
        0 <= st.total.neutral &&
            (local_supply || st.total.neutral <= _ionizing_es_neutral_supply(st, st.time)) ||
            throw(ArgumentError("ionizing ES neutral inventory is out of range"))
    else
        _ionizing_es_product_boundary(st, product_stock)
    end
    elastic = st.elastic
    if elastic isa _IonizingESRecoilNeutral
        _ionizing_es_recoil_state(elastic, elastic.total)
    end
    history = st.stream_history
    if history !== nothing
        redistributes = _ionizing_es_cell_redistribution(cell_stock)
        length(history.targets) == st.total.events &&
            length(history.used) == length(history.last_used) == length(st.neutral_streams) &&
            _ionizing_es_sum_weights(history.used) == st.total.neutral &&
            _ionizing_es_sum_weights(history.last_used) == st.last.neutral &&
            all(
                j ->
                    0 <= history.last_used[j] <= history.used[j] &&
                        (redistributes || history.used[j] <= _ionizing_es_stream_initial(st, j)),
                eachindex(history.used),
            ) ||
            throw(ArgumentError("ionizing ES neutral stream history disagrees with its inventory"))
    end
    if cell_stock isa _IonizingESCellStock
        reservoir = cell_stock.reservoir
        populated = if reservoir === nothing
            st.total.neutral - st.last.neutral < st.initial_neutral
        else
            any(>(0), reservoir.phase.opening)
        end
        active = _ionizing_es_cell_active(
            st,
            st.step,
            nparticles(st.species[1]) - st.last.events,
            populated,
        )
        length(cell_stock.witnesses) == st.last.events &&
            (cell_stock.batch_rng_before !== nothing) == active ||
            throw(ArgumentError("ionizing ES cell-stock witness disagrees with the last batch"))
    end
    impact = st.impact_recoil
    if impact !== nothing
        length(impact.witnesses) == st.last.events &&
            (iszero(st.last.events) || impact.batch_rng_before !== nothing) ||
            throw(ArgumentError("impact recoil witness inventory differs from latest births"))
        _ionizing_es_check_impact(impact.last, st.last.binding, st.last.events)
        _ionizing_es_check_impact(impact.total, st.total.binding, st.total.events)
    end
    bath = st.thermal_bath
    if bath isa _IonizingESCellMaxwellBath
        _ionizing_es_cell_maxwell_boundary(st, bath)
    elseif bath isa _IonizingESMaxwellBath
        unit_mass = _ionizing_es_maxwell_unit_mass(st)
        length(bath.targets) == st.total.events &&
            length(bath.witnesses) == st.last.events &&
            (iszero(st.last.events) || bath.batch_rng_before !== nothing) &&
            bath.last_debit.mass == unit_mass * st.last.neutral &&
            bath.total_debit.mass == unit_mass * st.total.neutral ||
            throw(ArgumentError("Maxwellian ionization bath history differs from its births"))
        if bath.feed !== nothing || bath.exhaust !== nothing
            _ionizing_es_maxwell_validate_bath_clock(
                bath.previous_time,
                st.time,
                st.step,
                es.last_dt[],
            )
        end
        if bath.exhaust !== nothing
            previous = _ionizing_es_maxwell_validate_exhaust(
                bath.last_exhaust,
                bath.total_exhaust,
                st.step,
            )
            stock = _ionizing_es_maxwell_state(st, bath, bath.total_debit, st.time, previous)
            expected = _ionizing_es_maxwell_split(bath.exhaust, bath.previous_time, st.time, stock)
            expected.removed == bath.last_exhaust ||
                throw(ArgumentError("Maxwellian exhaust differs from its accepted bath interval"))
        end
        _ionizing_es_maxwell_state(st, bath, bath.total_debit, st.time)
    end
    return nothing
end

function _validate_ionizing_es_clock(time::T, step::Int, primed::Bool, last_dt::T) where {T}
    _validate_checkpoint_clock_state((; time, step), T)
    (
        step == 0 ? iszero(time) && !primed && iszero(last_dt) :
        time > 0 && primed && 2floatmin(T) <= last_dt <= time
    ) || throw(ArgumentError("ionizing ES source clock and carried velocity phase differ"))
    # A later large interval may round away the preceding time. Only the
    # first interval necessarily starts from the exact clock origin.
    step == 1 &&
        time != last_dt &&
        throw(ArgumentError("ionizing ES first interval must equal the source time"))
    _resolved_step_clock_interval(time, step, last_dt) ||
        throw(ArgumentError("ionizing ES last interval cannot reach its source clock"))
    return nothing
end

function init!(st::IonizingElectrostaticPIC, species::AbstractVector)
    _ionizing_es_acquire!(st)
    try
        st.initialized &&
            throw(ArgumentError("ionizing ES already has an initial or restored phase"))
        _ionizing_es_validate_binding(st, species)
        sizehint!(_espic_collection(st.inner).owners, 2; shrink = false)
        init_espic!(st.inner, st.species)
        st.initialized = true
        return st
    finally
        st.busy[] = false
    end
end

function _ionizing_es_birth_tail(ps::ParticleSet{D,T}, n) where {D,T}
    rows = n+1:length(ps.weight)
    pick(a) = view(a, rows)
    return ParticleSet{D,T}(
        map(pick, ps.x),
        map(pick, ps.v),
        pick(ps.weight),
        pick(ps.id),
        pick(ps.tag),
        ps.q,
        ps.m,
    )
end

function _prime_ionizing_es_births!(Ep, E, g, newborn::ParticleSet, h, shape)
    gather_vector!(Ep, E, newborn, g, shape)
    factor = _validated_boris_factor(newborn)
    half = h / 2
    _espic_prime!(newborn, Ep, half, factor, half * _boris_native_factor(factor), Val(true))
    _require_finite_particle_velocities(newborn, "ionizing ES birth priming")
    return nothing
end

_ionizing_es_field_energy(fields, g) =
    _field_square_sum_exact(fields) * prod(_exact_rational, g.dx) / 2

mutable struct _IonizingESCooling
    kinetic_loss::_IonizingESQ
    recoil::NTuple{3,_IonizingESQ}
    bath_work::Union{Nothing,_IonizingESQ}
end

# For targets with stored velocities, accumulate the lab loss and frame work as exact products
# of binary numbers. Apply the electron mass once per batch. Recombined atoms have rational
# velocities, so they keep the per-event rational calculation, as does the checkpoint replay.
struct _IonizingESBinaryCooling
    loss::_ExactTripleSum
    recoil::NTuple{3,_ExactProductSum}
    work::_ExactTripleSum
end
function _IonizingESBinaryCooling()
    recoil = ntuple(_ -> _ExactProductSum(), 3)
    return _IonizingESBinaryCooling(_ExactTripleSum(), recoil, _ExactTripleSum())
end

function _ionization_receipt_frame(::_IonizingESBinaryCooling, source, k, drift)
    source isa _IonizationSampledTargetBatch && return source.samples[k]
    if source isa Union{_IonizationStreamBatch,_IonizationCellBatch}
        return source.velocities[source.targets[k]]
    end
    return drift
end

function _record_ionization_cooling!(
    sums::_IonizingESBinaryCooling,
    before,
    after,
    mass,
    weight,
    reference,
)
    for c = 1:3
        u, v = before[c], after[c]
        u == v && continue
        _add_product!(sums.recoil[c], weight, u)
        _add_product!(sums.recoil[c], -weight, v)
        _add_product!(sums.loss, weight, u, u)
        _add_product!(sums.loss, -weight, v, v)
        if reference !== nothing && !iszero(reference[c])
            _add_product!(sums.work, weight, reference[c], u)
            _add_product!(sums.work, -weight, reference[c], v)
        end
    end
    return nothing
end

function _ionizing_es_finish_cooling(sums::_IonizingESBinaryCooling, mass)
    m = _exact_rational(mass)
    work = m * _exact_rational(sums.work)
    recoil = map(p -> m * _exact_rational(p), sums.recoil)
    return _IonizingESCooling(m * _exact_rational(sums.loss) / 2 - work, recoil, work)
end

function _record_ionization_cooling!(
    receipt::_IonizingESCooling,
    before,
    after,
    mass,
    weight,
    reference,
)
    factor = _exact_rational(mass) * _exact_rational(weight)
    old, cooled = map(_exact_rational, before), map(_exact_rational, after)
    recoil = ntuple(d -> factor * (old[d] - cooled[d]), 3)
    if reference === nothing
        receipt.kinetic_loss += sum(d -> recoil[d] * (old[d] + cooled[d]), 1:3) / 2
    else
        receipt.kinetic_loss +=
            sum(d -> recoil[d] * (old[d] + cooled[d] - 2 * reference[d]), 1:3) / 2
        bath_work = receipt.bath_work
        if bath_work !== nothing
            receipt.bath_work = bath_work + sum(d -> reference[d] * recoil[d], 1:3)
        end
    end
    receipt.recoil = map(+, receipt.recoil, recoil)
    return nothing
end

function _ionization_candidate_probability(
    frame::NTuple{3,_IonizingESQ},
    velocity::NTuple{3,T},
    me::T,
    Eiz::T,
    rate,
    dt::T,
) where {T}
    Q = _exact_rational
    relative_speed_squared = sum(abs2, map(-, map(Q, velocity), frame))
    Q(me) * relative_speed_squared > 2 * Q(Eiz) || return nothing
    depth_squared = (Q(rate) * Q(dt))^2 * relative_speed_squared
    return -expm1(-_sqrt_from_exact(T, depth_squared))
end

# Compare offset + sign * sqrt(square) against x without rounding a root
# before a cancellation. The squared comparisons are on the positive side
# of the radical, so their direction is exact.
function _ionizing_es_compare_shifted_root(offset, square, negative_root, x)
    delta = x - offset
    if negative_root
        return delta >= 0 ? -1 : cmp(delta^2, square)
    end
    return delta <= 0 ? 1 : cmp(square, delta^2)
end

function _ionizing_es_round_shifted_root(::Type{T}, offset, square, negative_root) where {T}
    Q = _exact_rational
    sign = _ionizing_es_compare_shifted_root(offset, square, negative_root, zero(offset))
    iszero(sign) && return zero(T)
    negative = sign < 0
    positive_offset = negative ? -offset : offset
    reflected_root = xor(negative_root, negative)
    compare(n, e) = _ionizing_es_compare_shifted_root(
        positive_offset,
        square,
        reflected_root,
        _exact_binary_scale(Q(n), Int(e)),
    )
    minimum_exponent = exponent(nextfloat(zero(T)))
    one_integer = BigInt(1)
    if compare(one_integer, minimum_exponent) < 0
        return _round_exact_comparison(T, Int128(minimum_exponent) - 1, compare, negative)
    end
    # The target is between two finite stored velocities. Search only the
    # native exponent range, then use the shared midpoint/packing owner.
    lo, hi = minimum_exponent, exponent(floatmax(T)) + 1
    while hi - lo > 1
        middle = (lo + hi) >> 1
        if compare(one_integer, middle) < 0
            hi = middle
        else
            lo = middle
        end
    end
    return _round_exact_comparison(T, Int128(lo), compare, negative)
end

function _ionization_primary_after(
    frame::NTuple{3,_IonizingESQ},
    velocity::NTuple{3,T},
    me::T,
    Eiz::T,
    ::T,
) where {T}
    iszero(Eiz) && return velocity
    if T <: Union{Float32,Float64}
        # The components of the relative velocity keep their directions and lose the same factor.
        relative = map((v, u) -> _bounded(v) - _bounded(u), velocity, frame)
        energy = _bounded(me) * _formula_dot(identity, relative, relative) / _bounded(2.0)
        scale = _bounded_sqrt((energy - _bounded(Eiz)) / energy)
        rounded = map(velocity, frame, relative) do v, u, w
            _bounded_exact_zero(w) && return v, true
            value, certain = _bounded_round(T, _bounded(u) + w * scale)
            return value, certain && isfinite(value) && !iszero(value)
        end
        all(last, rounded) && return map(first, rounded)
    end
    return _ionization_exact_primary_after(frame, velocity, me, Eiz)
end

function _ionization_exact_primary_after(frame, velocity::NTuple{3,T}, me, Eiz) where {T}
    Q = _exact_rational
    relative = map(-, map(Q, velocity), frame)
    energy = Q(me) * sum(abs2, relative) / 2
    remaining = (energy - Q(Eiz)) / energy
    return ntuple(Val(3)) do c
        delta = relative[c]
        iszero(delta) && return velocity[c]
        return _ionizing_es_round_shifted_root(T, frame[c], delta^2 * remaining, delta < 0)
    end
end

function _ionizing_es_bulk(st, count, drift = st.neutral_velocity)
    Q = _exact_rational
    mass = (Q(st.factors[1][2]) + Q(st.factors[2][2])) * count
    velocity = map(Q, drift)
    return (
        mass = mass,
        energy = mass * sum(abs2, velocity) / 2,
        momentum = map(v -> mass * v, velocity),
    )
end

function _ionizing_es_birth_phase(newborns, stock)
    energy = _kinetic_energy_rational(newborns)
    momentum = _momentum_rational(newborns)
    return (energy = energy - stock.energy, momentum = map(-, momentum, stock.momentum))
end

_ionizing_es_stream_initial(st, j) = _ionizing_es_target_initial(st, st.neutral_streams, j)
_ionizing_es_target_initial(st, streams::Tuple, j) = st.initial_neutral * streams[j].fraction
_ionizing_es_target_initial(st, stock::_IonizingESCellStock, j) =
    _exact_rational(stock[j].inventory)

_ionizing_es_target_velocities(streams::Tuple) = map(row -> row.velocity, streams)
_ionizing_es_target_velocities(stock::_IonizingESCellStock) = map(row -> row.velocity, stock.rows)

_ionizing_es_cell_active(st, step, primaries, populated) =
    step > 0 && primaries > 0 && populated && _ionizing_es_has_cross_section(st.cross_section)

# The debits are sums of binary weights. Accumulate their integers
# without allocating a new reduced fraction for each cell. An integrated
# schedule can have an odd denominator and still needs the full sum.
function _ionizing_es_sum_weights(amounts)
    total = _DyadicSum()
    scratch = BigInt(0)
    for x in amounts
        d = denominator(x)
        d > 0 && count_ones(d) == 1 || return sum(amounts)
        iszero(x) && continue
        Base.GMP.MPZ.set!(scratch, numerator(x))
        _dyadic_add!(total, scratch, -trailing_zeros(d))
    end
    return _exact_rational(total)
end

function _ionizing_es_common_cell_velocity(stock::_IonizingESCellStock)
    velocity = first(stock.rows).velocity
    return all(row -> isequal(row.velocity, velocity), stock.rows) ? velocity : nothing
end

function _ionizing_es_stream_bulk(st, amounts)
    # All three moments are linear in inventory for a common velocity.
    stock = st.neutral_streams
    if stock isa _IonizingESCellStock
        velocity = _ionizing_es_common_cell_velocity(stock)
        if velocity !== nothing
            return _ionizing_es_bulk(st, _ionizing_es_sum_weights(amounts), velocity)
        end
    end
    z = zero(_IonizingESQ)
    mass = energy = z
    momentum = (z, z, z)
    for (j, amount) in enumerate(amounts)
        iszero(amount) && continue
        bulk = _ionizing_es_bulk(st, amount, st.neutral_streams[j].velocity)
        mass += bulk.mass
        energy += bulk.energy
        momentum = map(+, momentum, bulk.momentum)
    end
    return (; mass, energy, momentum)
end

function _ionizing_es_cell_inventory(st, used)
    return [_ionizing_es_stream_initial(st, j) - used[j] for j in eachindex(used)]
end

function _ionizing_es_stream_debits(st, targets, weights)
    length(targets) == length(weights) ||
        throw(ArgumentError("ionizing ES requires one neutral target for each birth pair"))
    debit = fill(zero(_IonizingESQ), length(st.neutral_streams))
    for (j, weight) in zip(targets, weights)
        1 <= j <= length(debit) || throw(ArgumentError("invalid ionizing ES neutral stream target"))
        debit[j] += _exact_rational(weight)
    end
    return debit
end

function _ionizing_es_stream_debits(st, targets, weights, used)
    debit = _ionizing_es_stream_debits(st, targets, weights)
    all(j -> debit[j] + used[j] <= _ionizing_es_stream_initial(st, j), eachindex(debit)) ||
        throw(ArgumentError("ionization batch exceeds the remaining target stream inventory"))
    return debit
end

function _ionizing_es_target_batch(
    st::IonizingElectrostaticPIC{D,T},
    rate_scale,
    section,
    remaining,
    used,
) where {D,T}
    streams = st.neutral_streams
    velocities = streams === nothing ? (st.neutral_velocity,) : map(row -> row.velocity, streams)
    frames = map(v -> map(_exact_rational, v), velocities)
    rates = if used === nothing
        (rate_scale * remaining,)
    else
        ntuple(length(velocities)) do j
            return rate_scale * (_ionizing_es_stream_initial(st, j) - used[j])
        end
    end
    threshold_speed_squared = 2 * _exact_rational(st.E_iz) / _ionizing_es_relative_energy_mass(st)
    bounds = _ionization_target_bounds(threshold_speed_squared, section, velocities, rates)
    foreach(j -> _add_ionization_limit!(T, bounds, 1, j), eachindex(rates))
    return _IonizationStreamBatch(
        frames,
        velocities,
        rates,
        threshold_speed_squared,
        section,
        fill(zero(_IonizingESQ), length(velocities)),
        Int[],
        bounds,
    )
end

# The target of a moving gas or of an impact with recoil, with bounds for the decisions.
_ionizing_es_single_target(st, ::Nothing, rate) = nothing
function _ionizing_es_single_target(st, frame::NTuple{3,_IonizingESQ}, rate)
    return _ionizing_es_single_target(st, frame, frame, _exact_rational(rate), nothing)
end
function _ionizing_es_single_target(st, impact::_IonizationImpactFrame, rate)
    return _ionizing_es_single_target(st, impact, impact.drift, _exact_rational(rate), nothing)
end
function _ionizing_es_single_target(st, impact::_IonizationTabulatedImpact, rate)
    return _ionizing_es_single_target(st, impact, impact.frame.drift, impact.density, impact.law)
end
function _ionizing_es_single_target(st, source, velocity, rate, law)
    threshold = 2 * _exact_rational(st.E_iz) / _ionizing_es_relative_energy_mass(st)
    bounds = _ionization_target_bounds(threshold, law, (velocity,), (rate,))
    return _IonizationSingleTarget(source, bounds)
end

function _ionizing_es_target_rates(
    st::IonizingElectrostaticPIC{D,T},
    section::Real,
    remaining,
) where {D,T}
    rate_scale, _ = _ionizing_es_target_law(st, section)
    history = st.stream_history
    if history === nothing
        exact = rate_scale * remaining
        rate = _from_exact(T, exact)
        isfinite(rate) && rate > 0 ||
            throw(ArgumentError("ionizing ES collision rate must remain finite and represented"))
        # A subnormal nσ can lose most of its digits before multiplication
        # by a large relative speed or duration restores an ordinary depth.
        return (rate < floatmin(T) && _exact_rational(rate) != exact ? exact : rate), nothing
    end
    return zero(T), _ionizing_es_target_batch(st, rate_scale, nothing, remaining, history.used)
end

function _ionizing_es_relative_energy_mass(st)
    impact = st.impact_recoil
    return impact === nothing ? _exact_rational(st.factors[1][2]) : impact.frame.reduced_mass
end

_ionizing_es_target_law(st, section::Real) =
    (_exact_rational(section) / prod(_exact_rational, st.inner.g.L), nothing)

function _ionizing_es_target_law(st, section::_IonizingESTabulatedSection)
    Q = _exact_rational
    law = merge(section.law, (energy_factor = _ionizing_es_relative_energy_mass(st) / 2,))
    return inv(prod(Q, st.inner.g.L)), law
end

function _ionizing_es_cell_batch(
    st,
    stock::_IonizingESCellStock{T},
    position,
    opening_inventory,
) where {T}
    n = length(stock)
    scale, law = _ionizing_es_target_law(st, st.cross_section)
    cell_scale = n * scale
    rates = map(weight -> cell_scale * weight, opening_inventory)
    velocities = _ionizing_es_target_velocities(stock)
    common = _ionizing_es_common_cell_velocity(stock)
    frames = if common === nothing
        map(v -> map(_exact_rational, v), velocities)
    else
        fill(map(_exact_rational, common), n)
    end
    g = st.inner.g
    inverse_cell_length = map((cells, period) -> cells / _exact_rational(period), g.n, g.L)
    threshold = 2 * _exact_rational(st.E_iz) / _ionizing_es_relative_energy_mass(st)
    return _IonizationCellBatch(
        frames,
        velocities,
        rates,
        threshold,
        law,
        Int[],
        position,
        g.n,
        inverse_cell_length,
        _IonizationCellWitness{T}[],
        _ionization_target_bounds(threshold, law, velocities, rates),
    )
end

function _ionizing_es_target_rates(
    st::IonizingElectrostaticPIC{D,T},
    section::_IonizingESTabulatedSection,
    remaining,
) where {D,T}
    impact = st.impact_recoil
    history = st.stream_history
    if impact !== nothing && history === nothing
        density = remaining / prod(_exact_rational, st.inner.g.L)
        law = (; section.law..., energy_factor = impact.frame.reduced_mass / 2)
        return zero(T), _IonizationTabulatedImpact(impact.frame, density, law)
    end
    scale, law = _ionizing_es_target_law(st, section)
    used = history === nothing ? nothing : history.used
    return zero(T), _ionizing_es_target_batch(st, scale, law, remaining, used)
end

include("ionizing_es_product_reuse.jl")

function _ionizing_es_motion_exchange(st, exchange)
    Q = _exact_rational
    bath_work = sum(c -> Q(st.neutral_velocity[c]) * exchange.recoil[c], 1:3)
    return (
        neutral_bulk_debit = _ionizing_es_bulk(st, exchange.neutral),
        bath_work = bath_work,
        primary_lab_loss = exchange.kinetic_loss + bath_work,
    )
end

_ionizing_es_elastic_distribution(elastic::_IonizingESElasticNeutral{T}) where {T} =
    elastic.velocity, zero(T)
function _ionizing_es_elastic_distribution(elastic::_IonizingESRecoilNeutral)
    parameters = _ionizing_es_recoil_parameters(elastic, elastic.total)
    return parameters.drift, parameters.thermal
end

_ionizing_es_elastic_rate(elastic::_IonizingESElasticNeutral, g) = elastic.nσ
function _ionizing_es_elastic_rate(elastic::_IonizingESRecoilNeutral{T}, g) where {T}
    elastic.nσ >= floatmin(T) && return elastic.nσ
    return elastic.inventory * _exact_rational(elastic.cross_section) / prod(_exact_rational, g.L)
end

function _ionizing_es_elastic_candidate!(
    elastic,
    es,
    electrons::ParticleSet{D,T},
    h,
    exact_depth,
) where {D,T}
    copy!(elastic.candidate_rng, elastic.rng)
    count = nparticles(electrons)
    count == 0 && return _zero_ionizing_es_elastic_exchange()
    _require_finite_particle_velocities(electrons, "ionizing ES elastic source")
    drift, thermal = _ionizing_es_elastic_distribution(elastic)
    sums = _IonizingESBinaryCooling()
    function receive(p, before, after)
        before == after && return nothing
        return _record_ionization_cooling!(
            sums,
            before,
            after,
            electrons.m,
            electrons.weight[p],
            nothing,
        )
    end
    _resize_espic_particle_workspaces!(es, count)
    rate = _ionizing_es_elastic_rate(elastic, es.g)
    # The electrostatic collection has completed its gather and drift. Its
    # private marker vectors can now hold the elastic velocity candidate.
    _neutral_mcc_apply!(
        receive,
        electrons,
        h,
        rate,
        thermal,
        elastic.mass,
        electrons.m,
        drift,
        elastic.candidate_rng,
        es.Ep,
        exact_depth,
    )
    exchange = _ionizing_es_finish_cooling(sums, electrons.m)
    return (bath_energy = exchange.kinetic_loss, bath_momentum = exchange.recoil)
end

function _ionizing_es_prescribed_exchange(elastic, exchange)
    drift_work = sum(c -> _exact_rational(elastic.velocity[c]) * exchange.bath_momentum[c], 1:3)
    return merge(
        exchange,
        (
            electron_kinetic_change = -exchange.bath_energy,
            drift_work = drift_work,
            bath_frame_energy = exchange.bath_energy - drift_work,
        ),
    )
end

function _ionizing_es_elastic_diagnostics(elastic::_IonizingESElasticNeutral)
    return (
        configuration = _ionizing_es_elastic_configuration(elastic),
        last = _ionizing_es_prescribed_exchange(elastic, elastic.last),
        total = _ionizing_es_prescribed_exchange(elastic, elastic.total),
    )
end

function _ionizing_es_recoil_exchange(exchange, before, after)
    return merge(
        exchange,
        (
            electron_kinetic_change = -exchange.bath_energy,
            bath_bulk_change = after.bulk_energy - before.bulk_energy,
            bath_thermal_change = after.thermal_energy - before.thermal_energy,
        ),
    )
end

function _ionizing_es_elastic_diagnostics(elastic::_IonizingESRecoilNeutral)
    initial = _ionizing_es_recoil_state(elastic, _zero_ionizing_es_elastic_exchange())
    previous = _ionizing_es_recoil_state(
        elastic,
        _ionizing_es_previous_elastic(elastic.total, elastic.last),
    )
    actual = _ionizing_es_recoil_parameters(elastic, elastic.total)
    return (
        configuration = _ionizing_es_elastic_configuration(elastic),
        reservoir = merge(
            actual.state,
            (
                bulk_velocity = actual.drift,
                thermal_speed = actual.thermal,
                temperature_energy = 2 * actual.state.thermal_energy / (3 * elastic.inventory),
            ),
        ),
        last = _ionizing_es_recoil_exchange(elastic.last, previous, actual.state),
        total = _ionizing_es_recoil_exchange(elastic.total, initial, actual.state),
    )
end

function _ionizing_es_react!(
    st::IonizingElectrostaticPIC{D,T},
    work,
    h,
    rate,
    batch,
    remaining,
    time,
    impact_work,
    cell_opening,
    exact_depth,
) where {D,T}
    e, i = work.staged
    ne, ni = nparticles(e), nparticles(i)
    z = zero(_IonizingESQ)
    impact = st.impact_recoil
    frame = if batch isa _IonizationTabulatedImpact
        _ionizing_es_single_target(st, batch, rate)
    elseif batch !== nothing
        batch
    elseif impact !== nothing
        _ionizing_es_single_target(st, impact.frame, rate)
    else
        gas = _ionizing_es_moving(st) ? map(_exact_rational, st.neutral_velocity) : nothing
        _ionizing_es_single_target(st, gas, rate)
    end
    history = st.stream_history
    receipt = if batch isa _IonizationProductBatch
        exact = _IonizingESCooling(z, (z, z, z), z)
        _IonizingESProductCooling(exact, Tuple{NTuple{3,T},NTuple{3,T}}[])
    else
        _IonizingESBinaryCooling()
    end
    impact_work === nothing || (impact_work.batch_rng_before = deepcopy(st.candidate_rng))
    cursor = Ref(st.nextid)
    nb = _ionize_mcc_batch!(
        receipt,
        e,
        i,
        h,
        rate,
        st.E_iz,
        zero(T),
        impact === nothing ? one(T) : impact.frame.neutral_mass,
        st.neutral_velocity,
        cursor,
        cursor,
        st.candidate_rng,
        frame,
        impact_work,
        exact_depth,
    )
    nb == 0 && return _zero_ionizing_es_exchange(), st.nextid, nothing, z
    cooling = if receipt isa _IonizingESProductCooling
        receipt.exchange
    else
        _ionizing_es_finish_cooling(receipt, e.m)
    end
    nextid = cursor[]
    nextid == _ionization_pairs_after(st.nextid, nb) ||
        throw(ArgumentError("ionizing ES next id must exceed all live ids"))
    newborn_e = _ionizing_es_birth_tail(e, ne)
    newborn_i = _ionizing_es_birth_tail(i, ni)
    consumed = _exact_float_sum(newborn_e.weight)
    (remaining === nothing || consumed <= remaining) ||
        throw(ArgumentError("ionization batch exceeds the remaining neutral inventory"))
    debit, stock = if batch isa _IonizationProductBatch
        _ionizing_es_product_debits(st, batch, newborn_e, receipt::_IonizingESProductCooling)
    elseif batch isa _IonizationCellMaxwellBatch
        bath = st.thermal_bath
        bath isa _IonizingESCellMaxwellBath || throw(
            ArgumentError("a sampled cell ionization batch requires its cell Maxwellian bath"),
        )
        recent = _ionizing_es_cell_maxwell_candidate(bath, batch, newborn_e.weight)
        recent, recent.total
    elseif batch isa _IonizationMaxwellBatch
        bath = st.thermal_bath
        bath isa _IonizingESMaxwellBath ||
            throw(ArgumentError("a sampled ionization batch requires its Maxwellian bath"))
        unit_mass = _ionizing_es_maxwell_unit_mass(st)
        recent = _ionizing_es_maxwell_debit(unit_mass, batch.samples, newborn_e.weight)
        # Check the depleted bath before field work or publication.
        cumulative = _ionizing_es_maxwell_combine(+, bath.total_debit, recent)
        state = _ionizing_es_maxwell_state(st, bath, cumulative, time)
        # Diagnostics and the next draw both require a representable distribution, including
        # after a withdrawal from a bath without feed or exhaust.
        if bath.feed !== nothing || bath.exhaust === nothing
            iszero(state.mass) || _ionizing_es_maxwell_parameters(T, state)
        end
        recent, recent
    elseif history === nothing
        nothing, _ionizing_es_bulk(st, consumed)
    else
        batch isa Union{_IonizationStreamBatch,_IonizationCellBatch} ||
            throw(ArgumentError("ionizing ES stream history requires a staged target batch"))
        debited = if batch isa _IonizationCellBatch
            amounts = _ionizing_es_stream_debits(st, batch.targets, newborn_e.weight)
            all(j -> amounts[j] <= cell_opening[j], eachindex(amounts)) || throw(
                ArgumentError("ionization batch exceeds the remaining cold cell stock"),
            )
            amounts
        else
            _ionizing_es_stream_debits(st, batch.targets, newborn_e.weight, history.used)
        end
        debited, _ionizing_es_stream_bulk(st, debited)
    end
    # The prescribed-target policy starts newborns at their stock velocity.
    # For finite-mass scattering, measure priming from the actual born velocities.
    es = st.inner
    old_field = _ionizing_es_field_energy(work.E, es.g)
    _espic_collection_fields!(es, work.staged)
    field_rounding = _ionizing_es_field_energy(work.E, es.g) - old_field
    newborns = (newborn_e, newborn_i)
    phase_reference =
        impact_work === nothing ? stock :
        (energy = _kinetic_energy_rational(newborns), momentum = _momentum_rational(newborns))
    _resize_espic_particle_workspaces!(es, nb)
    for newborn in newborns
        _prime_ionizing_es_births!(es.Ep, work.E, es.g, newborn, h, es.shape)
    end
    phase = _ionizing_es_birth_phase(newborns, phase_reference)
    return (
        events = nb,
        neutral = consumed,
        binding = _exact_rational(st.E_iz) * consumed,
        kinetic_loss = cooling.kinetic_loss,
        birth_phase_energy = phase.energy,
        field_rounding = field_rounding,
        recoil = cooling.recoil,
        birth_phase_momentum = phase.momentum,
    ),
    nextid,
    debit,
    something(cooling.bath_work, z)
end

function _ionizing_es_publish_inventory!(st::IonizingElectrostaticPIC, work)
    for (ps, staged) in zip(st.species, work.staged)
        count = nparticles(staged)
        previous = nparticles(ps)
        growth = max(count - previous, 0)
        _validate_particle_growth(ps, growth, "ionizing ES destination")
        count < previous &&
            _require_particle_resize_support(ps, count, "ionizing ES inventory change")
    end
    for (ps, staged) in zip(st.species, work.staged)
        for a in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
            sizehint!(a, nparticles(staged); shrink = false)
        end
    end
    # Reserve both complete destinations before the canonical in-place copies.
    for (ps, staged) in zip(st.species, work.staged)
        _restore_checkpoint_particles!(ps, _checkpoint_particle_state(staged))
    end
    return nothing
end

function step!(st::IonizingElectrostaticPIC{D,T}, species::AbstractVector, dt::Real) where {D,T}
    context = "ionizing ES step"
    h = _require_resolved_dt(context, _validated_nonnegative_dt(T, dt; name = context))
    iszero(h) && !iszero(dt) && throw(ArgumentError("ionizing ES dt must survive conversion"))
    _require_original_dt(context, h, dt)
    _ionizing_es_acquire!(st)
    try
        _ionizing_es_validate_binding(st, species)
        _ionizing_es_boundary(st)
        iszero(h) && return st
        time, step = _validated_step_clock(st.time, st.step, h)
        es = st.inner
        zero_stock = zero(_IonizingESQ)
        product_stock = st.product_stock
        cell_stock = st.neutral_streams
        reservoir = cell_stock isa _IonizingESCellStock ? cell_stock.reservoir : nothing
        # Cell births use their individual donor budgets. The evolving cell
        # stock needs no sum across cells during the reaction step.
        remaining =
            reservoir === nothing ? _ionizing_es_remaining_neutral(st, product_stock, time) :
            nothing
        active =
            (remaining === nothing || !iszero(remaining)) &&
            _ionizing_es_has_cross_section(st.cross_section) &&
            nparticles(st.species[1]) > 0
        history = st.stream_history
        work = _espic_collection(es)
        _espic_collection_advance_candidate!(es, st.species, work, h)
        elastic = st.elastic
        exact_elastic, exact_ionization = Ref(false), Ref(false)
        elastic_update = if elastic === nothing
            nothing
        else
            recent = _ionizing_es_elastic_candidate!(elastic, es, work.staged[1], h, exact_elastic)
            cumulative = (
                bath_energy = elastic.total.bath_energy + recent.bath_energy,
                bath_momentum = map(+, elastic.total.bath_momentum, recent.bath_momentum),
            )
            if elastic isa _IonizingESRecoilNeutral
                _ionizing_es_recoil_parameters(elastic, cumulative)
            end
            exact_depth = exact_elastic[] && recent != _zero_ionizing_es_elastic_exchange()
            (last = recent, total = cumulative, exact_depth = exact_depth)
        end
        rec = st.recombination
        recombination_update = if rec === nothing
            nothing
        else
            transport = _ionizing_es_recombination_transport(rec)
            ballistic = _ionizing_es_ballistic_candidate(transport, h)
            removed, recent =
                _ionizing_es_recombination_candidate!(st, rec, work, h, step, ballistic)
            removal_total =
                isempty(removed) ? rec.total : _ionizing_es_add_removal(rec.total, recent)
            sizehint!(rec.events, removal_total.events; shrink = false)
            _ionizing_es_reserve_ballistic!(ballistic, removal_total.events)
            (; removed, last = recent, total = removal_total, ballistic)
        end
        active = active && !isempty(work.staged[1].id)
        thermal_bath = st.thermal_bath
        maxwell_opening = if thermal_bath isa _IonizingESCellMaxwellBath
            _ionizing_es_cell_maxwell_opening(thermal_bath, es.g, h)
        else
            nothing
        end
        elapsed = reservoir === nothing ? nothing : reservoir.phase.elapsed + _exact_rational(h)
        cell_input = if reservoir === nothing
            nothing
        else
            _ionizing_es_cell_opening(reservoir, history.last_used, elapsed, es.g, h)
        end
        cell_opening = if cell_input !== nothing
            cell_input.opening
        elseif cell_stock isa _IonizingESCellStock && active
            _ionizing_es_cell_inventory(st, history.used)
        else
            nothing
        end
        if reservoir !== nothing
            active = active && any(>(0), cell_opening)
        end
        rate, batch = if !active
            zero(T), nothing
        elseif cell_stock isa _IonizingESCellStock
            zero(T), _ionizing_es_cell_batch(st, cell_stock, work.staged[1].x, cell_opening)
        elseif thermal_bath isa _IonizingESCellMaxwellBath
            zero(T),
            _ionizing_es_cell_maxwell_batch(
                st,
                thermal_bath,
                maxwell_opening.stock,
                work.staged[1].x,
            )
        elseif thermal_bath isa _IonizingESMaxwellBath
            zero(T),
            _ionizing_es_maxwell_batch(
                st,
                thermal_bath,
                st.cross_section,
                remaining,
                thermal_bath.total_debit,
                time,
            )
        elseif product_stock === nothing
            _ionizing_es_target_rates(st, st.cross_section, remaining)
        else
            zero(T), _ionizing_es_product_batch(st, product_stock, work.staged[1], h)
        end
        impact = st.impact_recoil
        impact_work = _ionizing_es_impact_candidate(impact)
        # The detached opening state lets restart replay the latest batch.
        maxwell_before = batch isa _IonizationSampledTargetBatch ? deepcopy(st.rng) : nothing
        cell_before = batch isa _IonizationCellBatch ? deepcopy(st.rng) : nothing
        last, next, debit, bath_work = if active
            copy!(st.candidate_rng, st.rng)
            _ionizing_es_react!(
                st,
                work,
                h,
                rate,
                batch,
                remaining,
                time,
                impact_work,
                cell_opening,
                exact_ionization,
            )
        else
            (_zero_ionizing_es_exchange(), st.nextid, nothing, zero_stock)
        end
        cell_update = if cell_stock isa _IonizingESCellStock
            witnesses =
                batch isa _IonizationCellBatch ? batch.witnesses : _IonizationCellWitness{T}[]
            length(witnesses) == last.events ||
                throw(ArgumentError("ionizing ES cell-stock witness count differs from births"))
            reservoir_phase = if reservoir === nothing
                nothing
            else
                _ionizing_es_cell_reservoir_candidate(reservoir, st.time, elapsed, cell_opening, debit)
            end
            transport_opening = cell_input === nothing ? nothing : cell_input.transport_opening
            (; witnesses, rng_before = cell_before, reservoir_phase, transport_opening)
        else
            nothing
        end
        total = iszero(last.events) ? st.total : _add_ionizing_es_exchange(st.total, last)
        impact_total = if impact !== nothing && impact_work !== nothing
            length(impact_work.witnesses) == last.events &&
                (impact_work.batch_rng_before !== nothing) == active || throw(
                ArgumentError("impact recoil candidate witnesses differ from event count"),
            )
            _ionizing_es_check_impact(impact_work.exchange, last.binding, last.events)
            _ionizing_es_impact_combine(+, impact.total, impact_work.exchange)
        else
            nothing
        end
        cumulative_bath_work = history === nothing ? zero_stock : history.bath_work + bath_work
        stream_update = if debit === nothing || history === nothing
            nothing
        else
            targets = (batch::Union{_IonizationStreamBatch,_IonizationCellBatch}).targets
            live = history::_IonizingESStreamHistory
            sizehint!(live.targets, total.events; shrink = false)
            (used = map(+, live.used, debit), last_used = debit, targets = targets)
        end
        product_update = if product_stock === nothing
            nothing
        else
            recombination_update === nothing &&
                throw(ArgumentError("neutral product reuse lost its recombination candidate"))
            recent = recombination_update.removed
            recent isa Vector{_IonizingESPartialRecombinationEvent{T}} ||
                throw(ArgumentError("neutral product reuse requires partial-weight production"))
            _ionizing_es_prepare_product_update(
                product_stock,
                debit,
                recent::Vector{_IonizingESPartialRecombinationEvent{T}},
                bath_work,
                total.events,
            )
        end
        cell_bath_update = if thermal_bath isa _IonizingESCellMaxwellBath
            _ionizing_es_cell_maxwell_phase(
                thermal_bath,
                maxwell_opening,
                batch,
                debit,
                work.staged[1].id,
                maxwell_before,
                bath_work,
                active,
                last.events,
                total.events,
            )
        else
            nothing
        end
        bath_update = if thermal_bath isa _IonizingESMaxwellBath
            samples, witnesses = if batch isa _IonizationMaxwellBatch
                ids = work.staged[1].id
                batch.samples, _ionizing_es_maxwell_witnesses(batch, ids)
            else
                NTuple{3,T}[], _IonizingESMaxwellWitness{T}[]
            end
            bath_recent = iszero(last.events) ? _ionizing_es_maxwell_zero_debit() : debit
            length(samples) == length(witnesses) == last.events &&
                bath_recent isa _IonizingESMaxwellDebit &&
                (maxwell_before !== nothing) == active ||
                throw(ArgumentError("Maxwellian ionization candidate differs from its births"))
            bath_total =
                iszero(last.events) ? thermal_bath.total_debit :
                _ionizing_es_maxwell_combine(+, thermal_bath.total_debit, bath_recent)
            last_exhaust, total_exhaust = if thermal_bath.exhaust !== nothing
                stock = _ionizing_es_maxwell_state(st, thermal_bath, bath_total, time)
                removed =
                    _ionizing_es_maxwell_split(thermal_bath.exhaust, st.time, time, stock).removed
                cumulative =
                    _ionizing_es_maxwell_combine(+, thermal_bath.total_exhaust, removed)
                _ionizing_es_maxwell_validate_exhaust(removed, cumulative, step)
                state = _ionizing_es_maxwell_state(st, thermal_bath, bath_total, time, cumulative)
                iszero(state.mass) || _ionizing_es_maxwell_parameters(T, state)
                removed, cumulative
            else
                if thermal_bath.feed !== nothing && !active
                    # An inactive reaction still admits the fed bath before
                    # publishing the new clock.
                    state = _ionizing_es_maxwell_state(st, thermal_bath, bath_total, time)
                    iszero(state.mass) || _ionizing_es_maxwell_parameters(T, state)
                end
                nothing, nothing
            end
            sizehint!(thermal_bath.targets, total.events; shrink = false)
            (
                samples = samples,
                witnesses = witnesses,
                last_debit = bath_recent,
                total_debit = bath_total,
                last_exhaust,
                total_exhaust,
                last_bath_work = bath_work,
                bath_work = thermal_bath.bath_work + bath_work,
                batch_rng_before = maxwell_before,
            )
        else
            nothing
        end
        # A step can consume different numbers of draws on each channel.
        # Check the next opening before publishing any of the trial state.
        _ionizing_es_validate_streams(
            active ? st.candidate_rng : st.rng,
            elastic === nothing ? nothing : elastic.candidate_rng,
            rec === nothing ? nothing : rec.candidate_rng,
        )
        inventory_changed =
            last.events > 0 ||
            (recombination_update !== nothing && recombination_update.last.events > 0)
        common_ids = if inventory_changed && rec isa _IonizingESRecombination
            _ionizing_es_common_ids(work.staged)
        end
        partial_update = if inventory_changed && rec isa _IonizingESPartialRecombination
            weights = work.staged[1].weight
            start = length(weights) - last.events
            births = _IonizingESBirthWeight{T}[
                (step = step, weight = weights[j]) for j = start+1:length(weights)
            ]
            sizehint!(rec.births, total.events; shrink = false)
            (; births, inventory = _ionizing_es_weight_inventory(work.staged))
        else
            nothing
        end
        if inventory_changed
            _ionizing_es_publish_inventory!(st, work)
            _espic_publish_fields!(es, work)
            es.primed[], es.last_dt[] = true, h
        else
            _espic_collection_publish!(es, st.species, work, h)
        end
        active && copy!(st.rng, st.candidate_rng)
        if elastic !== nothing && elastic_update !== nothing
            copy!(elastic.rng, elastic.candidate_rng)
            elastic.last, elastic.total = elastic_update.last, elastic_update.total
        end
        if recombination_update !== nothing
            copy!(rec.rng, rec.candidate_rng)
            append!(rec.events, recombination_update.removed)
            rec.last, rec.total = recombination_update.last, recombination_update.total
            _ionizing_es_publish_ballistic!(recombination_update.ballistic)
        end
        if rec isa _IonizingESRecombination && common_ids !== nothing
            rec.inventory = common_ids
        end
        if rec isa _IonizingESPartialRecombination && partial_update !== nothing
            append!(rec.births, partial_update.births)
            rec.inventory = partial_update.inventory
        end
        if history !== nothing
            if stream_update === nothing
                fill!(history.last_used, zero_stock)
            else
                copyto!(history.used, stream_update.used)
                copyto!(history.last_used, stream_update.last_used)
                append!(history.targets, stream_update.targets)
            end
            history.last_bath_work, history.bath_work = bath_work, cumulative_bath_work
        end
        if cell_update !== nothing
            cell_stock.witnesses = cell_update.witnesses
            cell_stock.batch_rng_before = cell_update.rng_before
            if reservoir !== nothing
                reservoir.phase = cell_update.reservoir_phase
                if reservoir.transport !== nothing
                    reservoir.transport.opening = cell_update.transport_opening
                end
            end
        end
        product_update === nothing || _ionizing_es_publish_product_update!(product_update)
        if impact !== nothing && impact_work !== nothing && impact_total !== nothing
            impact.witnesses = impact_work.witnesses
            impact.last, impact.total = impact_work.exchange, impact_total
            impact.batch_rng_before = impact_work.batch_rng_before
        end
        if thermal_bath isa _IonizingESCellMaxwellBath && cell_bath_update !== nothing
            _ionizing_es_cell_maxwell_publish!(thermal_bath, cell_bath_update)
        end
        if thermal_bath isa _IonizingESMaxwellBath && bath_update !== nothing
            if thermal_bath.feed !== nothing || thermal_bath.exhaust !== nothing
                thermal_bath.previous_time = st.time
            end
            append!(thermal_bath.targets, bath_update.samples)
            thermal_bath.witnesses = bath_update.witnesses
            thermal_bath.last_debit = bath_update.last_debit
            thermal_bath.total_debit = bath_update.total_debit
            thermal_bath.last_exhaust = bath_update.last_exhaust
            thermal_bath.total_exhaust = bath_update.total_exhaust
            thermal_bath.last_bath_work = bath_update.last_bath_work
            thermal_bath.bath_work = bath_update.bath_work
            thermal_bath.batch_rng_before = bath_update.batch_rng_before
        end
        st.time, st.step, st.nextid = time, step, next
        st.last, st.total = last, total
        # Impact replay needs every active rate. Cold schemas can infer a
        # pre-collision velocity only for a batch with exactly one birth.
        st.exact_subnormal_rate = rate isa _IonizingESQ && (impact !== nothing || last.events == 1)
        st.exact_ionization_depth = exact_ionization[]
        st.resolved_thermal_drift =
            batch isa _IonizationSampledTargetBatch && batch.corrected[] === true
        st.exact_elastic_depth = elastic_update !== nothing && elastic_update.exact_depth
        st.rounded_elastic_difference = false
        return st
    finally
        st.busy[] = false
    end
end

function electrostatic_diagnostics(st::IonizingElectrostaticPIC, species::AbstractVector)
    _ionizing_es_acquire!(st)
    try
        _ionizing_es_validate_binding(st, species)
        _ionizing_es_boundary(st)
        history = st.stream_history
        cell_owner = st.neutral_streams
        cell_resolved = cell_owner isa _IonizingESCellStock
        cell_remaining = if cell_resolved
            history === nothing &&
                throw(ArgumentError("cell-resolved ionization lacks stream history"))
            reservoir = cell_owner.reservoir
            if reservoir === nothing
                _ionizing_es_cell_inventory(st, history.used)
            else
                phase = reservoir.phase
                map(
                    j -> _ionizing_es_cell_available(phase, history.last_used, j),
                    eachindex(phase.opening),
                )
            end
        else
            nothing
        end
        neutral_remaining =
            cell_resolved ? sum(cell_remaining) :
            _ionizing_es_remaining_neutral(st, st.product_stock)
        diagnostic = merge(
            electrostatic_diagnostics(st.inner, st.species),
            (
                time = st.time,
                step = st.step,
                neutral_remaining = neutral_remaining,
                nextid = st.nextid,
                last_ionization = deepcopy(st.last),
                total_ionization = deepcopy(st.total),
            ),
        )
        elastic = st.elastic
        if elastic !== nothing
            diagnostic = merge(
                diagnostic,
                (neutral_elastic = deepcopy(_ionizing_es_elastic_diagnostics(elastic)),),
            )
        end
        rec = st.recombination
        if rec !== nothing
            diagnostic = merge(
                diagnostic,
                (
                    recombination = deepcopy((
                        last = rec.last,
                        total = rec.total,
                        products = _ionizing_es_recombination_products(st),
                    )),
                ),
            )
        end
        stock = st.product_stock
        if stock !== nothing
            reuse = (
                ionized_weight = st.total.neutral,
                last_bath_work = stock.last_bath_work,
                bath_work = stock.bath_work,
                last_primary_lab_loss = st.last.kinetic_loss + stock.last_bath_work,
                primary_lab_loss = st.total.kinetic_loss + stock.bath_work,
            )
            if _ionizing_es_residence(stock)
                reuse = merge(
                    reuse,
                    (policy = :ballistic_residence, residence_budget = stock.residence_budget),
                )
            elseif _ionizing_es_cell_local(stock)
                reuse = merge(reuse, (policy = :cell_local,))
            end
            return merge(diagnostic, (neutral_product_reuse = reuse,))
        end
        stream_stock = if history === nothing
            nothing
        else
            remaining = if cell_resolved
                cell_remaining
            else
                ntuple(length(st.neutral_streams)) do j
                    _ionizing_es_stream_initial(st, j) - history.used[j]
                end
            end
            inventory = _ionizing_es_stream_bulk(st, remaining)
            spread_energy =
                iszero(inventory.mass) ? zero(_IonizingESQ) :
                inventory.energy - sum(abs2, inventory.momentum) / (2 * inventory.mass)
            (
                velocity = _ionizing_es_target_velocities(st.neutral_streams),
                remaining_weight = remaining,
                remaining = inventory,
                velocity_spread_energy = spread_energy,
                last = (
                    debited_weight = cell_resolved ? copy(history.last_used) :
                                     Tuple(history.last_used),
                    neutral_debit = _ionizing_es_stream_bulk(st, history.last_used),
                    bath_work = history.last_bath_work,
                    primary_lab_loss = st.last.kinetic_loss + history.last_bath_work,
                ),
                total = (
                    debited_weight = cell_resolved ? copy(history.used) : Tuple(history.used),
                    neutral_debit = _ionizing_es_stream_bulk(st, history.used),
                    bath_work = history.bath_work,
                    primary_lab_loss = st.total.kinetic_loss + history.bath_work,
                ),
            )
        end
        if cell_resolved
            stream_stock === nothing &&
                throw(ArgumentError("cell-resolved ionization lacks stock diagnostics"))
            g = st.inner.g
            cell_volume = prod(_exact_rational, g.L) / length(cell_owner)
            cell_stock = merge(stream_stock, (; cell_volume))
            if length(g.n) > 1
                cell_stock = merge(cell_stock, (cell_shape = g.n,))
            end
            reservoir = cell_owner.reservoir
            if reservoir !== nothing
                if reservoir.transport !== nothing
                    transport = _ionizing_es_cell_transport_diagnostics(st, reservoir)
                    cell_stock = merge(cell_stock, (; transport))
                end
                if reservoir.supply !== nothing
                    supply = _ionizing_es_cell_supply_diagnostics(st, reservoir)
                    cell_stock = merge(cell_stock, (; supply))
                end
                if reservoir.exhaust !== nothing
                    exhaust = _ionizing_es_cell_exhaust_diagnostics(st, reservoir.phase)
                    cell_stock = merge(cell_stock, (; exhaust))
                end
            end
            return merge(diagnostic, (neutral_cell_stock = cell_stock,))
        end
        stream_stock === nothing ||
            (diagnostic = merge(diagnostic, (neutral_stream_stock = stream_stock,)))
        impact = st.impact_recoil
        if impact !== nothing
            return merge(
                diagnostic,
                (
                    impact_recoil = _ionizing_es_impact_diagnostics(
                        st,
                        impact,
                        diagnostic.neutral_remaining,
                        stream_stock,
                    ),
                ),
            )
        end
        thermal_bath = st.thermal_bath
        if thermal_bath isa _IonizingESCellMaxwellBath
            bath = deepcopy(_ionizing_es_cell_maxwell_diagnostics(st, thermal_bath))
            return merge(diagnostic, (neutral_cell_baths = bath,))
        elseif thermal_bath isa _IonizingESMaxwellBath
            bath = deepcopy(_ionizing_es_maxwell_diagnostics(st, thermal_bath))
            return merge(diagnostic, (neutral_bath = bath,))
        end
        (stream_stock === nothing && _ionizing_es_moving(st)) || return diagnostic
        remaining = _ionizing_es_bulk(st, diagnostic.neutral_remaining)
        motion = (
            velocity = st.neutral_velocity,
            remaining = remaining,
            last = _ionizing_es_motion_exchange(st, st.last),
            total = _ionizing_es_motion_exchange(st, st.total),
        )
        return merge(diagnostic, (neutral_motion = motion,))
    finally
        st.busy[] = false
    end
end
