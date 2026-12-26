"""
    raycon_annulus_ion_heating(mesh, units, prob, normalized_trace;
        ion_species, population, ion_power, deposition_scale, power_envelope=nothing,
        launch_energy=nothing, deposition=:midpoint)
    raycon_annulus_ion_heating(mesh, units, prob;
        ion_species, population, ion_power, deposition_scale, power_envelope=nothing,
        launch_energy=nothing, deposition=:midpoint, feedback=nothing, launch...)

Construct the calibrated Raycon ion receiver for
`ToroidalAnnulusHybridPIC(...; ion_rf_heating=...)`. The positive-charge
Raycon `ion_species` must match the normalized charge and mass of the
selected one-based hybrid `population`. `ion_power` is the managed launch
power in the hybrid normalization at unit envelope gain.
`deposition_scale` converts the selected raw Raycon deposition history
to fractions of that launch. The overload without a trace calls Raycon
with amplitude transport enabled. Supply
`feedback=(flux_surfaces=..., blend_span=..., poloidal_samples=...)`
to retrace from the accepted ion and electron temperatures and the
quasineutral density. The default feedback has one singly charged ion and
one singly charged electron. Add `ion_populations=(ray_species=>population, ...)`
to the feedback options to include every accepted ion population in the
trace. `ion_species` and `population` select one receiver in either mode.
The optional envelope and finite launch capacity apply to the managed launch.
The `deposition` option selects the same midpoint or resolved chord map as
[`raycon_annulus_heating`](@ref).
"""
function raycon_annulus_ion_heating(
    mesh::ToroidalAnnulusGrid{T},
    units::PlasmaUnits,
    prob::Raycon.RayconProblem,
    normalized_trace::NamedTuple;
    ion_species::Integer,
    population::Integer,
    ion_power::Real,
    deposition_scale::Real,
    power_envelope = nothing,
    launch_energy = nothing,
    deposition = :midpoint,
) where {T}
    _tah_geometry(mesh)
    geometry = _tah_rf_geometry(mesh, deposition)
    launch, capacity, scale, envelope, charge, mass = _tah_raycon_ion_inputs(
        T,
        units,
        prob,
        ion_species,
        population,
        ion_power,
        deposition_scale,
        power_envelope,
        launch_energy,
    )
    power, (mapped, outside, _) = _tah_raycon_ion_power(
        mesh,
        prob,
        normalized_trace,
        Int(ion_species),
        launch,
        scale,
        deposition,
    )
    return _TAHIonRFHeating{T}(
        geometry,
        Int(population),
        Int(ion_species),
        charge,
        mass,
        power,
        launch,
        mapped,
        outside,
        scale,
        envelope,
        capacity === nothing ? nothing : capacity / launch,
    )
end

function _tah_raycon_ion_power(mesh, prob, trace, species, launch, scale, deposition = :midpoint)
    power, partition, _ =
        _tah_raycon_ion_power_ledger(mesh, prob, trace, species, launch, scale, false, deposition)
    return power, partition
end

function _tah_raycon_ion_power_ledger(
    mesh,
    prob,
    trace,
    species,
    launch,
    scale,
    all_species,
    deposition = :midpoint,
)
    power, absorbed, mapped, other =
        _tah_ray_absorption_ledger(mesh, prob, trace, species, all_species, deposition)
    (absorbed + other) * scale <= 1 ||
        throw(ArgumentError("calibrated Raycon absorption exceeds the managed launch"))
    conversion = launch * scale
    sector_conversion = conversion / mesh.n[3]
    for i in eachindex(power)
        power[i] *= sector_conversion
    end
    partition =
        (mapped * conversion, (absorbed - mapped) * conversion, launch - absorbed * conversion)
    return power, partition, other * conversion
end

function _tah_raycon_ion_inputs(
    ::Type{T},
    units,
    prob,
    ion_species,
    population,
    ion_power,
    deposition_scale,
    envelope,
    energy,
) where {T}
    1 <= ion_species <= min(length(prob.acharge), length(prob.amass)) &&
        1 <= population <= typemax(Int) ||
        throw(ArgumentError("Raycon ion heating requires one-based species and population indices"))
    charge, mass = _tah_raycon_ion_species(T, units, prob, Int(ion_species))
    Q = _exact_rational
    launch = Q(_tah_initial_scalar("Raycon ion_power", ion_power, T; positive = true))
    scale = Q(
        _tah_initial_scalar("Raycon deposition_scale", deposition_scale, Float64; positive = true),
    )
    return launch,
    _tah_rf_launch_energy(energy, T),
    scale,
    _tah_rf_envelope(envelope, T),
    charge,
    mass
end

function _tah_raycon_ion_species(::Type{T}, units, prob, k) where {T}
    charge_number, mass_number = prob.acharge[k], prob.amass[k]
    isfinite(charge_number) && charge_number > 0 && isfinite(mass_number) && mass_number > 0 ||
        throw(
            ArgumentError("Raycon ion heating requires a positive finite species charge and mass"),
        )
    isfinite(prob.cnst.e) && prob.cnst.e > 0 && isfinite(prob.cnst.mp) && prob.cnst.mp > 0 || throw(
        ArgumentError("Raycon ion heating requires positive finite charge and mass references"),
    )
    Q = _exact_rational
    charge = _tah_round(
        T,
        Q(charge_number) * Q(prob.cnst.e) / Q(units.e),
        "normalized Raycon ion charge";
        preserve_nonzero = true,
    )
    mass = _tah_round(
        T,
        Q(mass_number) * Q(prob.cnst.mp) / Q(units.mi),
        "normalized Raycon ion mass";
        preserve_nonzero = true,
    )
    return charge, mass
end

function raycon_annulus_ion_heating(
    mesh::ToroidalAnnulusGrid{T},
    units::PlasmaUnits,
    prob::Raycon.RayconProblem;
    ion_species::Integer,
    population::Integer,
    ion_power::Real,
    deposition_scale::Real,
    power_envelope = nothing,
    launch_energy = nothing,
    feedback = nothing,
    deposition = :midpoint,
    launch...,
) where {T}
    _tah_geometry(mesh)
    geometry = _tah_rf_geometry(mesh, deposition)
    source = _tah_raycon_ion_inputs(
        T,
        units,
        prob,
        ion_species,
        population,
        ion_power,
        deposition_scale,
        power_envelope,
        launch_energy,
    )
    if feedback !== nothing
        return _tah_raycon_ion_feedback(
            mesh,
            units,
            prob,
            Int(ion_species),
            Int(population),
            feedback,
            (; launch...),
            source,
            geometry,
        )
    end
    traced = Raycon.trace_rays(units, prob; launch..., amplitude = true)
    return raycon_annulus_ion_heating(
        mesh,
        units,
        prob,
        traced;
        ion_species,
        population,
        ion_power,
        deposition_scale,
        power_envelope,
        launch_energy,
        deposition,
    )
end

include("annulus_ion_feedback.jl")
include("annulus_joint_ion_heating.jl")
