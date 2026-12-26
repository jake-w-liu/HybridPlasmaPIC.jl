# The shock of the open Hall model in front of a reflecting wall, and its mean profiles.
#
# Plasma with β_i = β_e = 1 streams against the wall at x = 0 with four Alfvén speeds, across the
# magnetic field. A reservoir at the other end keeps sending the same plasma. The electrons are
# isothermal, which is the closure that the model allows together with resistivity.
#
#   :resistive  one row of cells with the field along z and the resistivity 0.5
#   :hall       a plane with the field along y, the whole Hall term and no resistivity
if !isdefined(@__MODULE__, :_ShockProfileSnapshot)
    include(joinpath(@__DIR__, "..", "28_hybridvpic_perp_shock", "profiles.jl"))
end
using HybridPlasmaPIC, Random

# Shared by both kinds. The front moves at about two Alfvén speeds and stays far from the
# reservoir until the last profile.
const _OPEN_SHOCK = (drift = 4.0, Te = 0.5, Ti = 0.5, η = 0.5, length = 64.0)
# The row has the width of one, and the plane that of eight ion inertial lengths.
_open_shock_width(kind) = kind === :hall ? 8.0 : 1.0

# A setting has the number of cells along x and y, the steps in one inverse gyrofrequency, and the
# markers of the inflow per cell for the plasma at the start and for the plasma that enters.
const _OPEN_SHOCK_SETTINGS = (
    resistive = (cells = (768, 1), markers = 100, births = 100, steps = 200),
    hall = (cells = (256, 16), markers = 128, births = 128, steps = 100),
)
# Double the steps with the mesh. In one row double the markers per cell too. For independent
# deposits the pressure-gradient variance scales as 1/(markers * dx²), so this holds its product
# with the crossing time fixed. In the plane double the markers per area, rounding up.
function _open_shock_refinements(setting)
    (; cells, markers, births, steps) = setting
    fine = map(n -> n == 1 ? 1 : 2n, cells)
    share(count) = cells[2] == 1 ? 2count : cld(count, 2)
    mesh = (cells = fine, markers = share(markers), births = share(births), steps = 2steps)
    return (;
        base = setting,
        mesh,
        steps = (; setting..., steps = 2steps),
        markers = (; setting..., markers = 2markers, births = 2births),
        births = (; setting..., births = 2births),
    )
end

function _open_shock_model(kind, (; cells, markers, births, steps), seed)
    (; drift, Te, Ti, η, length) = _OPEN_SHOCK
    width, heat = _open_shock_width(kind), sqrt(Ti)
    op = MixedShockOperators((cells[1] + 1, cells[2]), (length, width))
    cell = length * width / prod(cells)
    count = markers * prod(cells)
    rng, ps = Xoshiro(seed), ParticleSet{2,Float64}(count)
    for p = 1:count
        ps.x[1][p], ps.x[2][p] = length * rand(rng), width * rand(rng)
        ps.v[1][p] = -drift + heat * randn(rng)
        ps.v[2][p], ps.v[3][p] = heat * randn(rng), heat * randn(rng)
    end
    ps.weight .= cell / markers
    inflow =
        OpenHallReservoir(1.0, drift, heat; tangent_spread = (heat, heat), weight = cell / births)
    closed = OpenHallReservoir(1.0, -1.0, 0.0)
    # More than all ions that enter until the last profile, and in one step.
    entering = drift * last(_SHOCK_PROFILE_TIMES) * births * prod(cells) / length
    most = ceil(Int, 1.5 * entering)
    st = OpenHallHybrid(
        op,
        HybridModel(IsothermalElectrons(Te); η = kind === :resistive ? η : 0.0),
        [ps],
        [(closed, inflow)];
        rng = Xoshiro(seed + 1000),
        ion_boundary = (:specular, :absorbing),
        targets = kind === :resistive ? ((0.0, 1.0), (0.0, 1.0)) : ((1.0, 0.0), (1.0, 0.0)),
        # The noise of the ions is far larger than this error of the field in a step.
        field_rtol = 1e-5,
        max_levels = 12,
        max_births = most,
        max_particles = count + most,
        max_draws = 100 * most,
    )
    return init!(st, [ps]), ps
end

# The means over y in the frame of case 28, where the field points along z. In the plane it points
# along y, so its profiles are turned about x. `stress` is the mean of the magnetic part of the
# flux of x momentum. Faraday's law uses the transverse electric field including the Hall and
# resistive terms. The periodic derivative in that law averages to zero.
function _open_shock_profile(kind, time, st, ps)
    op, f, turned = st.op, st.fields, kind === :hall
    nodes, rows = op.n
    turn((x, y, z)) = turned ? (x, -z, y) : (x, y, z)
    average(values) = vec(sum(values; dims = 2)) ./ rows
    raw = zeros(_SHOCK_PROFILE_LENGTH, nodes)
    foreach((row, B) -> raw[row, :] .= average(B), 2:4, turn(f.B))
    raw[14, :] .= average(f.pe)
    for p in eachindex(ps.weight)
        a, b, wa, wb = HybridPlasmaPIC._cic_sbp(ps.x[1][p], op.dx[1], nodes)
        x, y, z = turn((ps.v[1][p], ps.v[2][p], ps.v[3][p]))
        moments = (1.0, x, y, z, x^2, y^2, z^2, x * y, y * z, z * x)
        for (i, shape) in ((a, wa), (b, wb))
            part = ps.weight[p] * shape / (op.sbp.H[i] * op.L[2])
            for (row, moment) in zip((1, 5, 6, 7, 8, 9, 10, 11, 12, 13), moments)
                raw[row, i] = muladd(part, moment, raw[row, i])
            end
        end
    end
    all(isfinite, raw) || error("nonfinite open Hall shock profile at t=$time")
    stress = average(@. (f.B[2]^2 + f.B[3]^2 - f.B[1]^2) / 2)
    return _ShockProfileSnapshot(time, copy(op.coordinates[1]), raw), stress, average(turn(f.E)[2])
end

# Follow one shock, and call `watch(time, model)` at every whole time. `created_energy` compares
# the energy that the scheme creates, without the work of the magnetic penalty, with the kinetic
# energy that enters.
function _open_shock_history(
    kind,
    setting;
    seed,
    times = _SHOCK_PROFILE_TIMES,
    watch = Returns(nothing),
)
    st, ps = _open_shock_model(kind, setting, seed)
    history = _ShockProfileSnapshot[]
    stresses, electric = Vector{Float64}[], Vector{Float64}[]
    seconds = @elapsed for time = 1:last(times)
        for _ = 1:setting.steps
            step!(st, [ps], 1 / setting.steps)
        end
        watch(time, st)
        time in times || continue
        snapshot, stress, ey = _open_shock_profile(kind, Float64(time), st, ps)
        push!(history, snapshot)
        push!(stresses, stress)
        push!(electric, ey)
    end
    total = open_hall_diagnostics(st).source.cumulative
    created = sum(total.energy_residual) / 2 - total.field.sat_work
    created_energy = Float64(created / total.event_energy)
    r = st.last_report
    cost = (; seconds, ions = length(ps.weight), r.level, stages = r.rhs_evaluations)
    return (; history, stresses, electric, created_energy, cost)
end

# The three jump conditions of a front with the speed `speed` that is steady on average: the mean
# mass flux, magnetic flux and momentum flux of the shocked plasma, relative to the inflow. The
# averages leave out the wall and the overshoot, like the compression of case 28. Keep the
# frozen-in estimate from the mean flow as a separate check alongside the full Faraday flux.
function _open_shock_jumps(history, stresses, electric, fronts, speed)
    fluxes = zeros(4)
    for (snapshot, stress, ey, front) in zip(history, stresses, electric, fronts)
        shocked = findall(x -> 5 < x < front - 8, snapshot.x)
        n, bz, mx, txx, pe = (@view(snapshot.raw[row, shocked]) for row in (1, 4, 5, 8, 14))
        mean(values) = sum(values) / length(shocked)
        fluxes .+= (
            mean(@. mx - speed * n),
            mean(@. (mx / n - speed) * bz),
            # The flux of (u - speed) times itself, with the thermal and the magnetic pressure.
            mean(@. txx - 2speed * mx + speed^2 * n + pe) + mean(@view stress[shocked]),
            mean(@view ey[shocked]) - speed * mean(bz),
        )
    end
    (; drift, Te, Ti) = _OPEN_SHOCK
    inflow = drift + speed
    reference = (-inflow, -inflow, inflow^2 + Te + Ti + 1 / 2, -inflow)
    return fluxes ./ length(history) ./ reference .- 1
end
