# julia --startup-file=no --threads=1 --project=. benchmark/open_heat_reference.jl
module OpenHeatReference
using HybridPlasmaPIC
using Random
const Q = Rational{BigInt}

# Limited conduction between two nonperiodic walls. At unit density a steady
# state carries one flux q from the left wall to the right wall:
#   q = F cap/(cap + F),  F = K(T)|T'|,  cap = alpha T^(3/2)/sqrt(m),
# so T solves the initial value problem K(T) T' = -q/(1 - q/cap(T)). It is
# integrated here on its own. The exact interior entropy production is
# q (1/T_right - 1/T_left).
#
# The opening field interval of a step freezes n = 1 and ui = 0, so pressure
# changes only by conduction and wall heat. The interval is one segment with
# dt proportional to dx^2. Starting from the measured left wall heat and
# summing nodal energy changes gives the flux through every interior face,
# including the sign and size of both wall terms.
#
# Gates, fixed before any result:
# - The centered aligned law averages its two node samples on each face, also
#   next to the walls, so flux and entropy are order 2. CENTERED_LIMIT is dx^2.
# - The planar donor law caps with the hotter end node, hence order 1.
#   DONOR_LIMIT is dx.
# - Without the cap the same profiles must miss q by CONTROL_MISS. They are
#   chosen so that cap/(cap + F) is at most 0.81 at the cold wall.
# - Rounding of p enters a face flux as a sum of H dp/((gamma-1) dt), which is
#   at most ROUNDING N^2 eps at dt = dx^2/16.
const SIZES = (32, 64, 128)
const CENTERED_BAND = 0.25
const DONOR_BAND = 0.1
const CENTERED_LIMIT = 1 / 128^2
const DONOR_LIMIT = 1 / 128
const CONTROL_MISS = 0.1
const ROUNDING = 64

const GAMMA = 5 / 3
const MASS = 0.25
const LEFT = 1.5
const TRANSVERSE_FIELD = 0.75
const FIELD_SCALE = 0.5
const PARALLEL = 1.0
const PERPENDICULAR = 0.2
# K_xx for a field along y with the regularized direction B/sqrt(B^2 + B0^2).
const PROJECTED =
    PERPENDICULAR +
    (PARALLEL - PERPENDICULAR) * FIELD_SCALE^2 / (FIELD_SCALE^2 + TRANSVERSE_FIELD^2)
const DONOR_CONDUCTIVITY = 0.4375
# Robin wall conductance, and a heat capacity large enough that the bath drift
# G dt/C stays far below the donor error.
const CONDUCTANCE = 2.0
const CAPACITY = 1024.0

# Spitzer growth saturates at `reference`. Both cases keep T on one side.
const CASES = (
    (name = :spitzer, aligned = true, alpha = 0.125, flux = 0.0625, reference = 2.0),
    (name = :constant, aligned = true, alpha = 0.25, flux = 0.125, reference = 0.5),
    (name = :donor, aligned = false, alpha = 0.25, flux = 0.125, reference = 0.5),
)

function conductivity(case, T)
    base = case.aligned ? PROJECTED : DONOR_CONDUCTIVITY
    return base * min(1.0, T / case.reference)^2.5
end

function profile(case, N)
    function slope(T)
        fraction = case.flux * sqrt(MASS) / (case.alpha * T^1.5)
        @assert fraction < 1
        return -case.flux / (conductivity(case, T) * (1 - fraction))
    end
    # 4096 RK4 steps across the gap leave an error near 1e-14.
    inner = 4096 ÷ N
    h = 1 / (N * inner)
    T = LEFT
    nodes = [T]
    for _ = 1:N
        for _ = 1:inner
            a = slope(T)
            b = slope(T + h / 2 * a)
            c = slope(T + h / 2 * b)
            d = slope(T + h * c)
            T += h / 6 * (a + 2b + 2c + d)
        end
        push!(nodes, T)
    end
    return nodes
end

robin(T) = (coefficient = CONDUCTANCE, temperature = T, heat_capacity = CAPACITY)

function prepare(case, N, opening, alpha)
    op = MixedShockOperators((N + 1, 1), (1.0, 1.0))
    # Cell-centred ions put half their charge on each adjacent node. The end
    # nodes own half a cell, so the density is exactly one everywhere.
    ions = ParticleSet{2,Float64}(N)
    ions.x[1] .= ((1:N) .- 0.5) ./ N
    fill!(ions.x[2], 0.0)
    fill!(ions.weight, 1 / N)
    closed = OpenHallReservoir(0.0, 0.0, 0.0)
    q = case.flux
    policy = if case.aligned
        (
            electron_conductivity = (;
                parallel = PARALLEL,
                perpendicular = PERPENDICULAR,
                reference_temperature = case.reference,
                magnetic_scale = FIELD_SCALE,
                electron_mass = MASS,
                alpha,
            ),
            electron_thermal_bath = ((outward_flux = -q,), (outward_flux = q,)),
            targets = ((TRANSVERSE_FIELD, 0.0), (TRANSVERSE_FIELD, 0.0)),
        )
    else
        (
            electron_conductivity = (; scalar = DONOR_CONDUCTIVITY, electron_mass = MASS, alpha),
            electron_thermal_bath = (
                robin(first(opening) + q / CONDUCTANCE),
                robin(last(opening) - q / CONDUCTANCE),
            ),
            electron_pressure_transport = :planar_donor,
        )
    end
    species = [ions]
    st = OpenHallHybrid(
        op,
        HybridModel(EvolvingElectrons(GAMMA)),
        species,
        [(closed, closed)];
        pe = reshape(copy(opening), N + 1, 1),
        electron_inflow_pressure = (first(opening), last(opening)),
        rng = Xoshiro(41),
        max_levels = 4,
        max_births = 0,
        max_particles = N,
        max_draws = 0,
        policy...,
    )
    init!(st, species)
    @assert all(isone, st.fields.n)
    return st, species
end

# Return the flux through each interior face and the entropy production rate.
function transported(case, N, opening, alpha)
    st, species = prepare(case, N, opening, alpha)
    # The largest decay rate is 8 k_par (gamma-1)/dx^2, so dt times it is 1/3.
    dt = 1 / (16 * N^2)
    step!(st, species, dt)
    @assert st.last_report.births == st.last_report.exits == 0
    thermal = open_hall_diagnostics(st; donor_entropy = !case.aligned).electron_pressure
    wall = thermal.bath.history.last
    net = map(-, wall.inward, wall.outward)
    h = Q(dt)
    if case.aligned
        # Prescribed heat enters on the left and leaves on the right exactly.
        @assert net == (Q(case.flux) * h, -Q(case.flux) * h)
    else
        # The finite walls give up exactly what the plasma receives.
        energy = map(r -> r.energy - r.initial_energy, thermal.bath.finite_reservoirs)
        @assert energy == map(-, net)
    end
    H = st.op.sbp.H
    stored = [
        Q(H[i]) * (Q(st.fields.pe[i, 1]) - Q(opening[i])) / (Q(GAMMA) - 1) for i = 1:(N+1)
    ]
    @assert sum(stored) == thermal.history.last.delta_energy
    flux = Float64.((net[1] .- cumsum(stored)) ./ h)
    @assert abs(flux[end] + Float64(net[2] / h)) < ROUNDING * N^2 * eps(Float64)
    entropy =
        case.aligned ? thermal.conduction.history.last.ideal_entropy :
        thermal.donor_entropy.interior.production
    return (flux = flux[1:N], entropy = Float64(entropy / h), wall = Float64(net[1] / h))
end

function measure(case, N)
    opening = profile(case, N)
    q = case.flux
    production = q * (1 / last(opening) - 1 / first(opening))
    result = transported(case, N, opening, case.alpha)
    error = (
        flux = maximum(abs, result.flux ./ q .- 1),
        entropy = abs(result.entropy / production - 1),
    )
    # 2^40 times the cap leaves the conductive flux of the same profile.
    free = transported(case, N, opening, case.alpha * 2.0^40)
    control = (
        flux = maximum(abs, free.flux ./ q .- 1),
        entropy = abs(free.entropy / production - 1),
    )
    saturation = q * sqrt(MASS) / (case.alpha * last(opening)^1.5)
    ends = (first(opening), last(opening))
    println((; case.name, N, ends, saturation, wall = result.wall, error, control))
    @assert abs(result.wall / q - 1) < CONDUCTANCE * ROUNDING * eps(Float64) + CONDUCTANCE / N^2
    @assert minimum(control) > CONTROL_MISS
    return error
end

function main()
    println((; julia = VERSION, projected = PROJECTED, sizes = SIZES))
    for case in CASES
        expected, band, limit =
            case.aligned ? (2, CENTERED_BAND, CENTERED_LIMIT) : (1, DONOR_BAND, DONOR_LIMIT)
        coarse = measure(case, first(SIZES))
        for N in Base.tail(SIZES)
            fine = measure(case, N)
            order = map((a, b) -> log2(a / b), coarse, fine)
            println((; case.name, N, order))
            @assert all(p -> abs(p - expected) < band, order)
            coarse = fine
        end
        @assert maximum(coarse) < limit
    end
    return nothing
end

main()
end
