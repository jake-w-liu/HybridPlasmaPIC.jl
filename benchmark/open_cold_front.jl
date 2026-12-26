# julia --startup-file=no --threads=1 --project=. benchmark/open_cold_front.jl
#
# A pressure jump from one to zero in a closed interval, or its reflected
# periodic continuation along the transverse axis of an open Hall plasma.
# One complete step holds the opening density and velocity fixed in all
# field stages. Unit density, gamma=2 and unit conductivity give T_t = T''.
module OpenColdFront

using HybridPlasmaPIC, Random

const TIME = 1 / 64
const SIZES = (8, 16, 32)
const Q = Rational{BigInt}

# Reflect at the insulated wall. A node on the discontinuity represents
# equal halves of the two states.
coordinate(i, j, n, transverse) = (transverse ? min(j - 1, 2n - j + 1) : i - 1) / n
opening(x) = x == 0.5 ? 0.5 : Float64(x < 0.5)

# Integrating the initial step against cos(kπx) gives this Neumann series.
# For k >= 17 the exponential is below 5e-20, and each later term is
# smaller by at least a factor of 100.
coefficient(k) = 2 * sinpi(k / 2) * exp(-(k * π)^2 * TIME) / (k * π)
reference(x) = 0.5 + sum(k -> coefficient(k) * cospi(k * x), 1:2:15)

function prepare(n, transverse)
    nx, ny = transverse ? (2, 2n) : (n, 1)
    length_y = transverse ? 2.0 : 1.0
    op = MixedShockOperators((nx + 1, ny), (1.0, length_y))
    x = [coordinate(i, j, n, transverse) for i = 1:(nx+1), j = 1:ny]
    pe = opening.(x)
    # Each cell-centred ion supplies half the charge for each adjacent
    # x node. The end nodes also have half the volume.
    ions = ParticleSet{2,Float64}(nx * ny)
    for p = 1:(nx*ny)
        j, i = divrem(p - 1, nx)
        ions.x[1][p] = (i + 0.5) / nx
        ions.x[2][p] = length_y * j / ny
        ions.weight[p] = length_y / (nx * ny)
    end
    closed = OpenHallReservoir(0.0, 0.0, 0.0)
    species = [ions]
    st = OpenHallHybrid(
        op,
        HybridModel(EvolvingElectrons(2.0)),
        species,
        [(closed, closed)];
        pe = copy(pe),
        electron_conductivity = 1.0,
        electron_pressure_transport = transverse ? :multidimensional_donor : :planar_donor,
        electron_inflow_pressure = (0.0, 0.0),
        pressure_atol = 1 / 1024,
        pressure_rtol = 0.0,
        rng = Xoshiro(20261226),
        max_levels = 12,
        max_births = 0,
        max_particles = nx * ny,
        max_draws = 0,
    )
    init!(st, species)
    @assert all(isone, st.fields.n)
    return (; st, species, x, pe, length_y)
end

function measure(n, transverse)
    (; st, species, x, pe, length_y) = prepare(n, transverse)
    timed = @timed step!(st, species, TIME)
    @assert st.last_report.births == st.last_report.exits == 0
    result = st.fields.pe
    @assert all(t -> 0 <= t <= 1, result)
    @assert any(i -> iszero(pe[i]) && result[i] > 0, eachindex(pe))
    thermal = open_hall_diagnostics(st; donor_entropy = true).electron_pressure
    ledger = thermal.history.last
    cold = thermal.donor_entropy.interior.cold_heat
    @assert cold > 0
    @assert all(iszero, ledger.outward_enthalpy) && iszero(ledger.pressure_work)
    nx, ny = size(pe, 1) - 1, size(pe, 2)
    # Weigh the endpoints directly, without using the solver's SBP norm.
    volume(i) = (i == 1 || i == nx + 1 ? 1 // 2 : 1 // 1) * Q(length_y) / (nx * ny)
    change = sum(
        volume(i) * (Q(result[i, j]) - Q(pe[i, j])) for i = 1:(nx+1), j = 1:ny
    )
    @assert change == ledger.delta_energy == ledger.rk_defect
    @assert abs(change) <= 256eps(Float64) * length_y
    mode = sum(
        Float64(volume(i)) * result[i, j] * cospi(x[i, j]) for i = 1:(nx+1), j = 1:ny
    )
    amplitude = 2 * mode / length_y
    error = abs(amplitude / coefficient(1) - 1)
    pointwise = maximum(abs, result - reference.(x))
    println((;
        transverse,
        n,
        error,
        pointwise,
        cold_heat = Float64(cold),
        energy_change = Float64(change),
        st.last_report.level,
        timed.time,
        timed.bytes,
        peak_rss = Sys.maxrss(),
    ))
    flush(stdout)
    # For the first mode the factors are u*cot(u) and exp(-4t*n²*sin²(u)),
    # u = π/(2n). The leading relative error is π²(1-π²t)/(12n²).
    # Allow 1/n² for this mode and 4/n² for the full profile.
    @assert error <= 1 / n^2 && pointwise <= 4 / n^2
    return error
end

for transverse in (false, true)
    errors = map(n -> measure(n, transverse), SIZES)
    orders = log2.(errors[1:2] ./ errors[2:3])
    println((; transverse, orders))
    @assert all(p -> 1.9 < p < 2.1, orders)
end

end
