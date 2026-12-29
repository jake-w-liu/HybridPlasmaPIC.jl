include("../inventory/setup.jl")
using LinearAlgebra
const CASE = setup(DEUTERIUM)
const T0 = Float64(Q(CASE.base.T[1]) / ions(CASE).ray.temperature)
const Power = 256.0
const GRID = CASE.mesh
const h = STEP / 2
function profile(case)
    # Equal 1/2-step dose, except for the dark reference. Third item = leading pressure impulse / steady.
    case == :off && return ((0, 1), (0, 0), 0, nothing)
    case == :steady && return ((0, 1), (1 / 2, 1 / 2), 1, nothing)
    case == :rising && return ((0, 1), (0, 1), 2 / 3, nothing)
    case == :falling && return ((0, 1), (1, 0), 4 / 3, nothing)
    case == :early && return ((0, 1 / 4), (2, 2), 7 / 4, nothing)
    case == :late && return ((3 / 4, 1), (2, 2), 1 / 4, nothing)
    case == :earlycap && return ((0, 1), (2, 2), 7 / 4, Power * h / 2)
    case == :turn && return ((0, 1 / 4, 1), (0, 1, 0), 7 / 6, nothing)
    case == :half && return ((0, 1), (1, 1), 3 / 2, Power * h / 2)
end
function fields(key, wall, n)
    t, g, impulse, capacity = profile(key)
    pulse = (times = map(x -> x * h, t), gains = g)
    source =
        electrons(CASE; electron_power = Power, power_envelope = pulse, launch_energy = capacity)
    opts = wall ? (; particle_boundary = :specular) : (;)
    s0 = beams(CASE, 1, 1, 1, T0)
    # Quiescent cold start isolates pressure-driven acceleration.
    foreach(v -> fill!(v, 0), s0.v)
    st, p = plasma(CASE, [s0], T0; rf_heating = source, opts...)
    initial = copy(st.fields.pe)
    opening = copy(st.fields.n)
    markers = deepcopy(s0)
    scale = st.closure.γ - 1
    density = []
    for i = 1:n
        step!(st, p, h / n)
        d = toroidal_annulus_diagnostics(st, p)
        @test iszero(d.accounting_defect)
        @test !wall || d.material.last_wall.count == (0, 0)
        e = d.rf_heating
        @test e.cumulative_launch_energy ==
              e.cumulative_work +
              e.cumulative_unabsorbed_residual +
              e.cumulative_outside_absorbed_energy
        !isempty(e.opening_density_and_temperature) &&
            push!(density, Float64.(e.gain_one_power_density))
    end
    e = toroidal_annulus_diagnostics(st, p).rf_heating
    @test e.cumulative_launch_energy == (key == :off ? Q(0) : Q(Power * h / 2))
    capacity === nothing || @test iszero(e.launch_reservoir.remaining_energy)
    return (;
        signal = vcat(only(p).v...),
        dp = st.fields.pe - initial,
        impulse,
        markers,
        opening,
        density,
        scale,
        work = Float64(e.cumulative_work),
    )
end
function leading(state)
    m = GRID
    nr, nu, nv = m.n
    # Explicit trigonometric differentiation matrix for an odd periodic grid.
    D = [a == b ? 0.0 : (-1)^(abs(a - b)) / (2sinpi((a - b) / nu)) for a = 1:nu, b = 1:nu]
    a = state.scale .* first(state.density)
    gradtheta = a * transpose(D)
    field = zeros(m.n..., 3)
    for I in CartesianIndices(state.opening)
        i, j, k = Tuple(I)
        l, r = max(i - 1, 1), min(i + 1, nr)
        dr = (a[r, j] - a[l, j]) / ((r - l) * m.dx[1])
        dtheta = gradtheta[i, j] / (m.r_inner + (i - 1) * m.dx[1])
        su, cu = sincospi(2 * (j - 1) / nu)
        sv, cv = sincospi(2 * (k - 1) / nv)
        gR = dr * cu - dtheta * su
        gZ = (dr * su + dtheta * cu) / m.elongation
        field[I, :] .= -[gR * cv, gR * sv, gZ] / state.opening[I]
    end
    p = state.markers
    force = zeros(length(p.weight), 3)
    for index in eachindex(p.weight), I in CartesianIndices(state.opening)
        w = prod(1:3) do j
            delta = p.x[j][index] - (I[j] - 1) * m.dx[j]
            j > 1 && (delta -= round(delta))
            max(0, 1 - abs(delta / m.dx[j]))
        end
        force[index, :] .+= w .* field[I, :]
    end
    return (velocity = vec(force) * h^2 / 4, pressure = repeat(a, 1, 1, nv) * h / 2)
end
@testset "Equal-work RF response over a step and resolved quarter-step windows" begin
    for wall in (false, true), n in (1, 4)
        dark = fields(:off, wall, n)
        flat = fields(:steady, wall, n)
        independent = leading(flat)
        signal = flat.signal - dark.signal
        @test norm(signal - independent.velocity) / norm(signal) < 0.001
        @test norm(flat.dp - dark.dp - independent.pressure) / norm(independent.pressure) < 0.001
        for key in (:rising, :falling, :early, :late, :earlycap, :turn, :half)
            f = fields(key, wall, n)
            gain = dot(f.signal - dark.signal, signal) / sum(abs2, signal)
            residual = norm(f.signal - dark.signal - f.impulse * signal) / norm(signal)
            p_error = norm(f.dp - dark.dp - independent.pressure) / norm(independent.pressure)
            @test p_error < 0.001
            if n == 1
                @test f.work == flat.work
                expected =
                    wall || key in (:earlycap, :half) ? 1.0 :
                    key == :early ? 5 / 3 :
                    key == :late ? 1 / 3 :
                    key == :turn ? (4 * (1 / 8 + 5 / 24) + 1 / 2) * 2 / 3 : f.impulse
                @test abs(gain - expected) < 0.001
            end
            if !wall && (key in (:rising, :falling) || n == 4)
                @test residual < 0.01
            end
            println((;
                wall,
                n,
                key,
                ratio = gain,
                physical = f.impulse,
                residual,
                p_error,
                work = f.work,
                rss = Int(Sys.maxrss()),
            ))
            flush(stdout)
        end
    end
end
