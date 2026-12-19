# julia --startup-file=no --threads=1 --project=. benchmark/aligned_heat_reference.jl
module AlignedHeatReference
using HybridPlasmaPIC
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# Field-aligned scalar heat with the harmonic saturation
#   q = q0 cap/(cap + |q0|),  q0 = -K grad T,  cap = alpha p sqrt(T/m),
# on one period of the profiles below. All of them are smooth and div B = 0.
# Entropy is produced at the rate -int q.grad T/T^2.
#
# The Yee fluid and the quasineutral hybrid share a face law with
#   K = k_perp + (k_par - k_perp)(B0^2 + Bx^2)/(B0^2 + |B|^2)
# and take the cap from the hotter node. The periodic spectral closures use
# k_perp + (k_par - k_perp) bx^2 and cap the full three-component flux at each
# node. Both may scale K by (T/T0)^(5/2), and T stays below T0 here.
#
# Gates, fixed before any result:
# - The unlimited face law is centered, hence order 2 in flux and entropy.
# - A hot-side cap moves the cap by half a cell, hence order 1. The relative
#   shift is at most (3/2)(dx/2) max|T'/T| + (dx/2) max|n'/n| = 2.03 dx, so
#   every face error on the finest mesh must stay below CAP_SHIFT dx.
# - T is band limited, so the spectral gradient is exact and the nodal cap
#   fraction must match the formula to rounding. The limited flux behaves like
#   x|x| where q0 changes sign. Its product with grad(1/T), which vanishes at
#   the same point, has a jump in the third derivative, so quadrature is
#   order 4. SPECTRAL_LIMIT is (2 pi dx)^4/8 at N = 64.
# - Dropping the cap, or the projection onto B, must miss on the finest mesh
#   by CONTROL_MISS, which exceeds the largest admitted error 2.1/128.
const CAP_SHIFT = 2.1
const CONTROL_MISS = 0.03
const CENTERED_BAND = 0.1
const DONOR_BAND = 0.1
const SPECTRAL_BAND = 0.25
const SPECTRAL_LIMIT = (2pi / 64)^4 / 8

const GAMMA = 5 / 3
const MASS = 0.25
const PARALLEL = 1 / 8
const PERPENDICULAR = 1 / 64
const FIELD_SCALE = 0.5
const AXIAL_FIELD = 5 / 8
const REFERENCE = 2.0

temperature(x) = 1 + cospi(2x) / 4
gradient(x) = -pi * sinpi(2x) / 2
density(x) = 1 + sinpi(2x) / 4
magnetic(x) = (AXIAL_FIELD, sinpi(2x) / 2, cospi(4x) / 4)
scaling(x, spitzer) = spitzer ? (temperature(x) / REFERENCE)^2.5 : 1.0

function face_conductivity(x, spitzer)
    _, By, Bz = magnetic(x)
    normal = FIELD_SCALE^2 + AXIAL_FIELD^2
    aligned = normal / (normal + By^2 + Bz^2)
    return scaling(x, spitzer) * (PERPENDICULAR + (PARALLEL - PERPENDICULAR) * aligned)
end

heat_cap(x, alpha, n) = alpha * n(x) * temperature(x) * sqrt(temperature(x) / MASS)

function face_flux(x, alpha, spitzer, n; conductivity = face_conductivity)
    classical = -conductivity(x, spitzer) * gradient(x)
    alpha === nothing && return classical
    cap = heat_cap(x, alpha, n)
    return classical * cap / (cap + abs(classical))
end

# The integrand is periodic with at worst a cubic kink, so this rule is exact
# to about (1/points)^4.
period_mean(f; points = 2^14) = sum(f(j / points) for j = 0:(points-1)) / points
production(flux) = period_mean(x -> -flux(x) * gradient(x) / temperature(x)^2)

function specification(spitzer)
    base = (
        parallel = PARALLEL,
        perpendicular = PERPENDICULAR,
        magnetic_scale = FIELD_SCALE,
    )
    return spitzer ? merge(base, (reference_temperature = REFERENCE,)) : base
end

edge_field(c, N) = [magnetic((i - 0.5) / N)[c] for i = 1:N]

# Compare one set of face fluxes, positive from node i to node i+1.
function assess(name, N, flux, entropy, alpha, spitzer, n)
    edges = [(i - 0.5) / N for i = 1:N]
    exact(x) = face_flux(x, alpha, spitzer, n)
    target = exact.(edges)
    scale = maximum(abs, target)
    isotropic(x, s) = PARALLEL * scaling(x, s)
    unprojected(x) = face_flux(x, alpha, spitzer, n; conductivity = isotropic)
    error = (
        flux = maximum(abs, flux .- target) / scale,
        entropy = abs(entropy / production(exact) - 1),
    )
    controls = (unprojected = abs(entropy / production(unprojected) - 1),)
    if alpha !== nothing
        free = production(x -> face_flux(x, nothing, spitzer, n))
        controls = merge(controls, (uncapped = abs(entropy / free - 1),))
    end
    println((; name, N, alpha, spitzer, error, entropy, controls))
    return (; error, control = minimum(controls))
end

function refine(measure, sizes, expected, band)
    coarse = measure(first(sizes))
    for N in Base.tail(sizes)
        fine = measure(N)
        order = map((a, b) -> log2(a / b), coarse.error, fine.error)
        println((; N, order))
        @assert all(p -> abs(p - expected) < band, order)
        coarse = fine
    end
    @assert maximum(coarse.error) < CAP_SHIFT / last(sizes)
    @assert coarse.control > CONTROL_MISS
    return nothing
end

# The exact face map of the adiabatic Yee fluid on a frozen state.
function yee_face(N, alpha, spitzer)
    nodes = [(i - 1) / N for i = 1:N]
    n = density.(nodes)
    energy = n .* temperature.(nodes) ./ (GAMMA - 1)
    fields = (B = ntuple(c -> edge_field(c, N), 3),)
    stored = similar(energy)
    transfer = Vector{Q}(undef, N)
    # The face sum 2 h (gamma-1) k_par/dx^2 = 1/6 stays below min(n) = 3/4.
    h = one(Q) / N^2
    report = H._yee_electron_heat_map(
        energy,
        n,
        GAMMA,
        H._yee_electron_conductivity(specification(spitzer), Float64),
        h,
        one(Q) / N,
        Float64;
        saturation = alpha === nothing ? nothing : Q(alpha)^2 / Q(MASS),
        fields,
    ) do i, value, amount, _
        stored[i] = value
        transfer[i] = amount
    end
    @assert report.storage == (sum(Q, stored) - sum(Q, energy)) / N
    @assert abs(report.storage) < eps(maximum(energy))
    @assert alpha === nothing ? iszero(report.cap_fraction_squared) :
            0 < report.cap_fraction_squared < 1
    flux = Float64.(transfer ./ h)
    inverse = n ./ ((GAMMA - 1) .* energy)
    entropy = sum(flux[i] * (inverse[mod1(i + 1, N)] - inverse[i]) for i = 1:N)
    return assess(:yee_face, N, flux, entropy, alpha, spitzer, density)
end

# One full step of the fluid model. The step is proportional to dx^2, so the
# transport that precedes the heat map moves T by only O(dx^3).
function yee_model(N, alpha, spitzer)
    nodes = [(i - 1) / N for i = 1:N]
    n = density.(nodes)
    model = YeeColdElectronFluid(
        YeeGrid((N,), (1.0,); boundaries = (:periodic,));
        ion_charge = n,
        electron_mass = MASS,
        adiabatic_index = GAMMA,
        electron_conductivity = specification(spitzer),
        electron_heat_flux_limit = alpha,
    )
    model.density .= n
    model.internal_energy .= n .* temperature.(nodes) ./ (GAMMA - 1)
    for c = 1:3
        model.fields.B[c] .= edge_field(c, N)
    end
    init!(model)
    step!(model, 1 / (4 * N^2))
    heat = yee_cold_electron_diagnostics(model).conduction
    flux = Float64.(heat.last_face_energy ./ heat.last_duration)
    coefficient = [face_conductivity((i - 0.5) / N, spitzer) for i = 1:N]
    error = maximum(abs, heat.last_face_classical_conductivity .- coefficient) / PARALLEL
    cap = Float64(heat.last_max_cap_fraction_squared)
    println((; N, conductivity_error = error, cap))
    # Centered face temperature: (5/2)(dx^2/8) max|T''/T| = 4/N^2 for Spitzer.
    @assert error < 5 / N^2
    @assert 0 < cap < 1
    inverse = inv.(temperature.(nodes))
    entropy = sum(flux[i] * (inverse[mod1(i + 1, N)] - inverse[i]) for i = 1:N)
    return assess(:yee_model, N, flux, entropy, alpha, spitzer, density)
end

# The same face law inside the quasineutral inertial hybrid at unit density.
function quasineutral_face(N, alpha, spitzer)
    nodes = [(i - 1) / N for i = 1:N]
    ions = ParticleSet{1,Float64}(N; q = 1, m = 1)
    ions.x[1] .= nodes .+ 1 / (2N)
    fill!(ions.weight, 1 / N)
    model = QuasineutralInertialHybrid(
        YeeGrid((N,), (1.0,); boundaries = (:periodic,)),
        [ions];
        electron_mass = MASS,
        guide_field = AXIAL_FIELD,
        adiabatic_index = GAMMA,
        electron_conductivity = specification(spitzer),
        electron_heat_flux_limit = alpha,
        magnetic = (edge_field(2, N), edge_field(3, N)),
        internal_energy = temperature.(nodes) ./ (GAMMA - 1),
    )
    @assert all(isone, quasineutral_inertial_state(model).density)
    heat = quasineutral_inertial_diagnostics(model).conduction
    flux = Float64.(heat.face_heat_flux)
    # The nodal power is the difference of the two adjoining face fluxes.
    @assert all(
        heat.nodal_heat_rate[i] == heat.face_heat_flux[mod1(i - 1, N)] - heat.face_heat_flux[i]
        for i = 1:N
    )
    return assess(
        :quasineutral_face,
        N,
        flux,
        Float64(heat.entropy_rate),
        alpha,
        spitzer,
        x -> 1.0,
    )
end

# Nodal ratio |q0|/cap of the full flux vector in the spectral law.
function spectral_point(x, alpha, spitzer)
    B = magnetic(x)
    norm2 = sum(abs2, B)
    G = gradient(x)
    projection = (PARALLEL - PERPENDICULAR) * B[1] * G / norm2
    along = projection .* B
    classical = scaling(x, spitzer) .* (along[1] + PERPENDICULAR * G, along[2], along[3])
    ratio = sqrt(sum(abs2, classical)) / heat_cap(x, alpha, density)
    return (; axial = classical[1], ratio)
end

function spectral(N, alpha, spitzer)
    g = FourierGrid((N,), (1.0,))
    nodes = [(i - 1) / N for i = 1:N]
    n = density.(nodes)
    pe = n .* temperature.(nodes)
    B = ntuple(c -> [magnetic(x)[c] for x in nodes], 3)
    options = (;
        κ_parallel = PARALLEL,
        κ_perpendicular = PERPENDICULAR,
        electron_mass = MASS,
        alpha,
    )
    closure =
        spitzer ?
        FieldAlignedSpitzerConductingElectrons(
            GAMMA;
            options...,
            reference_temperature = REFERENCE,
        ) : FieldAlignedFluxLimitedConductingElectrons(GAMMA; options...)
    quotient = H._conduction_quotient!(zeros(Q, g.n), pe, n, g)
    source = zeros(Q, g.n)
    work = H._conduction_storage(g, closure)
    report = H._flux_limited_conduction!(
        source,
        quotient,
        one(Q),
        closure,
        pe,
        B,
        work,
        g;
        budget = true,
    )
    @assert iszero(sum(source))
    @assert 0 < report.max_prepared_cap_fraction_squared < 1
    points = map(x -> spectral_point(x, alpha, spitzer), nodes)
    fraction = maximum(p -> p.ratio / (1 + p.ratio), points)
    cap_error = abs(sqrt(Float64(report.max_constitutive_cap_fraction_squared)) - fraction)
    function rate(capped)
        return period_mean() do x
            p = spectral_point(x, alpha, spitzer)
            return p.axial * gradient(x) / (temperature(x)^2 * (capped ? 1 + p.ratio : 1.0))
        end
    end
    exact = rate(true)
    entropy = Float64(report.entropy_bracket) / N
    error = (entropy = abs(entropy / exact - 1),)
    control = abs(entropy / rate(false) - 1)
    println((; spectral = N, alpha, spitzer, entropy, exact, error, control, fraction, cap_error))
    # Spectral differentiation amplifies rounding by at most the top mode.
    @assert cap_error < 64 * N * eps(Float64)
    @assert control > CONTROL_MISS
    return error
end

function spectral_orders(alpha, spitzer)
    coarse = spectral(16, alpha, spitzer)
    for N in (32, 64)
        fine = spectral(N, alpha, spitzer)
        order = log2(coarse.entropy / fine.entropy)
        println((; spectral = N, order))
        @assert abs(order - 4) < SPECTRAL_BAND
        coarse = fine
    end
    @assert coarse.entropy < SPECTRAL_LIMIT
    return nothing
end

function main()
    println((; julia = VERSION, parallel = PARALLEL, perpendicular = PERPENDICULAR))
    for spitzer in (false, true)
        refine(N -> yee_face(N, nothing, spitzer), (32, 64, 128), 2, CENTERED_BAND)
        refine(N -> yee_face(N, 1 / 64, spitzer), (256, 512, 1024), 1, DONOR_BAND)
        refine(N -> yee_model(N, 1 / 64, spitzer), (128, 256, 512), 1, DONOR_BAND)
    end
    refine(N -> yee_face(N, 1 / 8, false), (256, 512, 1024), 1, DONOR_BAND)
    refine(N -> quasineutral_face(N, 1 / 64, false), (32, 64, 128), 1, DONOR_BAND)
    spectral_orders(1 / 8, false)
    spectral_orders(1 / 64, true)
    return nothing
end

main()
end
