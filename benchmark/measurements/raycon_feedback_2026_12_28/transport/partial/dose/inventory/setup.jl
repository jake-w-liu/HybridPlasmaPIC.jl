using HybridPlasmaPIC, Test, Serialization
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
function setup(ions...; T = Float64, temperature = 3.0, shaping...)
    masses, charges, parts = first.(ions), map(ion -> ion[2], ions), last.(ions)
    count = length(ions) + 1
    prob = H.Raycon.RayconProblem(;
        eq = H.Raycon.cmod_parameters().eq,
        amass = [1 / 1836; masses...],
        acharge = [-1.0; charges...],
        n0 = [1e20; 1e20 .* parts...],
        na = fill(0.9, count),
        nb = fill(1.0, count),
        t0 = fill(temperature, count),
        ta = fill(0.9, count),
        tb = fill(1.0, count),
        freq = 60e6,
        kphi = -10.0,
    )
    # The unit of the density is the prescribed one on the sampled surface.
    base = H.Raycon.plasma_profiles(prob, 0.4)
    units = PlasmaUnits(base.n[1], 1.0, 2prob.cnst.mp, prob.cnst.e, 4e-7 * pi, prob.cnst.c)
    di = inertial_length(units)
    shape = (R0 = 0.67 / di, r_inner = 0.04 / di, r_outer = 0.14 / di, elongation = 1.6)
    mesh = ToroidalAnnulusGrid((3, 5, 3); shape..., shaping..., T)
    direction = (s = 0.4, theta = 0.001, kr = -31.5 * di, kz = 0.0)
    launch = (; direction..., sigma_span = 8e-3, max_conversions = 0)
    # The model measures the temperature in this unit.
    return (; prob, units, mesh, launch, base)
end
const DEUTERIUM = (2.0, 1.0, 1.0)
const HALVES = fill((2.0, 1.0, 0.5), 2)
const SURFACE = (flux_surfaces = (0.4,), blend_span = (0.1, 0.7), poloidal_samples = 64)
const PAIRS = (2 => 1, 3 => 2)
const POWER = 1 / 4

# A source for the electrons, for one ion species, for one of several species or for all of them.
function electrons((; prob, units, mesh, launch); feedback = SURFACE, scale = 1, options...)
    feedback === nothing || (feedback = (; feedback..., deposition_scale = scale))
    selected = (; electron_species = 1, electron_power = POWER, feedback)
    return raycon_annulus_heating(mesh, units, prob; selected..., launch..., options...)
end
function ions((; prob, units, mesh, launch); feedback = SURFACE, scale = 1, options...)
    receiver = (ion_species = 2, population = 1, ion_power = POWER, deposition_scale = scale)
    selected = (; receiver..., feedback, launch...)
    return raycon_annulus_ion_heating(mesh, units, prob; selected..., options...)
end
one_of(case; pairs = PAIRS, options...) =
    ions(case; feedback = (; SURFACE..., ion_populations = pairs), options...)
function joint((; prob, units, mesh, launch); pairs = PAIRS, scale = 1, options...)
    feedback = (; SURFACE..., ion_populations = pairs)
    selected = (; ion_power = POWER, deposition_scale = scale, feedback)
    return raycon_annulus_ion_heating(mesh, units, prob, pairs; selected..., launch..., options...)
end

function plasma((; mesh), species, pe; options...)
    beta0 = toroidal_annulus_vacuum_flux(mesh; strength = 1.0)
    fields = (; beta0, pe0 = fill(pe, mesh.n), pressure_reservoir = (pe, pe))
    return init!(ToroidalAnnulusHybridPIC(mesh, species; fields..., options...), species), species
end
# Two opposed beams in every cell, which give the ions a temperature.
function beams((; mesh), q, m, number_density, temperature)
    T = typeof(mesh.R0)
    p = ParticleSet{3,T}(2^2 * 2 * 5 * 3; q, m)
    loading = (; number_density = T(number_density), particles_per_cell = (2, 1, 2))
    load_toroidal_annulus_cold!(p, mesh; loading...)
    # The direction changes twice in every cell along the torus.
    direction = (-1) .^ floor.(Int, 2 .* p.x[3] ./ mesh.dx[3])
    foreach(v -> v .= sqrt(T(temperature / m)) .* direction, p.v)
    return p
end
const STEP = 1 / 1024
