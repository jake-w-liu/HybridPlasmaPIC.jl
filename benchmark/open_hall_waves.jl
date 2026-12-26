# Hall waves between the open faces of `OpenHallHybrid`: growth and reflection.
#
#   julia --threads=1 --project=. benchmark/open_hall_waves.jl
#
# The plasma is uniform with the density 1, flows along x with the speed V and carries the field
# By = 1. A small wave cos(ky y) on it obeys a linear equation. This script solves that equation
# with a dense matrix and compares the result with the field steps of the model.
#
# An inflow carries field energy V b²/2 into the domain. The boundary penalty of the speed s
# removes s b², so every wave stays bounded for s >= V/2. A packet that meets a face at rest shows
# how much of its energy the face returns.
#
# With a uniform normal field, the current of an open face is the adjoint of the curl, and the
# electric field vanishes at a wall. No wave may grow then either.
using HybridPlasmaPIC, LinearAlgebra
using Random: Xoshiro
const H = HybridPlasmaPIC

const TRANSVERSE = 8 # Points along y, which hold one wave
const AMPLITUDE = 1e-6 # The equation neglects squares of the wave.
const LIMIT = 1e-3 # Largest relative difference between both fields

"""
The matrix of the linear equation for b(x) exp(i ky y), and the maps between b at all nodes and
the coordinates in which it acts. These span the waves without divergence whose normal field and
normal current vanish at the faces. With a `normal` field, a current may cross the `walls`.
"""
function linear_problem(nodes, dx, ky, V, speeds, normal, walls; hall = 1)
    D = zeros(nodes, nodes)
    for i = 1:nodes
        a, b = max(i - 1, 1), min(i + 1, nodes)
        D[i, a] -= 1 / ((b - a) * dx)
        D[i, b] += 1 / ((b - a) * dx)
    end
    one, Z = Matrix{ComplexF64}(I, nodes, nodes), zeros(ComplexF64, nodes, nodes)
    K = im * ky * one
    curl = [Z Z K; Z Z -D; -K D Z]
    times(x, y, z) = [Z -z*one y*one; z*one Z -x*one; -y*one x*one Z] # The cross product
    weight = fill(dx, nodes)
    weight[[1, end]] ./= 2
    current, norm = copy(curl), Diagonal(repeat(weight, 3))
    for (i, wall) in zip((1, nodes), walls), row in (nodes + i, 2nodes + i)
        iszero(normal) || wall || (current[row, :] = (inv(norm)*curl'*norm)[row, :])
    end
    # The pencil benchmark also solves two deliberately incorrect Hall laws.
    hall == 1 || (current .*= hall)
    electric = -times(V, 0, 0) - times(normal, 1, 0) * current
    for (i, wall) in zip((1, nodes), walls)
        wall && (electric[i:nodes:end, :] .= 0)
    end
    rate = -curl * electric
    for c = 2:3, (i, speed) in ((1, speeds[1]), (nodes, speeds[2]))
        rate[(c-1)*nodes+i, (c-1)*nodes+i] -= speed / weight[i]
    end
    face(c, i) = transpose([k == (c - 1) * nodes + i for k = 1:3nodes])
    # The normal current at a face is i ky bz.
    closed = [face(3, i) for (i, wall) in zip((1, nodes), walls) if !wall]
    conditions = reduce(vcat, closed; init = [D K Z; face(1, 1); face(1, nodes)])
    root = sqrt.(repeat(weight, 3))
    basis = nullspace(conditions ./ transpose(root); rtol = 1e-10)
    inside, outside = basis' .* transpose(root), basis ./ root
    return inside * rate * outside, inside, outside
end

function model(op::MixedShockOperators{2}, V, speeds, normal, walls)
    nx, ny = op.n
    particles = ParticleSet{2,Float64}((nx - 1) * ny)
    for (p, (i, j)) in enumerate(Iterators.product(1:(nx-1), 1:ny))
        particles.x[1][p], particles.x[2][p] = (i - 0.5) * op.dx[1], (j - 0.5) * op.dx[2]
        particles.v[1][p] = V
    end
    particles.weight .= prod(op.dx)
    source(drift, wall) =
        wall ? OpenHallReservoir(1.0, -1.0, 0.0) :
        OpenHallReservoir(1.0, drift, 0.1; weight = prod(op.dx))
    st = OpenHallHybrid(
        op,
        HybridModel(IsothermalElectrons(0.1)),
        [particles],
        [(source(V, walls[1]), source(-V, walls[2]))];
        rng = Xoshiro(1),
        max_levels = 8,
        max_births = 10_000,
        max_particles = 100_000,
        max_draws = 1_000_000,
        # The rounding of the unit field exceeds a fixed part of the small wave.
        projection_atol = 1e-13,
        work_atol = 1e-13,
        targets = ((1.0, 0.0), (1.0, 0.0)),
        sat_speeds = speeds,
        normal_field = normal,
        ion_boundary = map(wall -> wall ? :specular : :absorbing, walls),
    )
    return init!(st, [particles])
end

"Run the field of `wave(x)` and return the wave in both solutions at the start and at the end."
function compare(wave, setting)
    (; nodes, length, ky, V, speeds, dt, steps, normal, walls) =
        (; normal = 0.0, walls = (false, false), setting...)
    op = MixedShockOperators((nodes, TRANSVERSE), (length, 2pi / ky))
    st = model(op, V, speeds, normal, walls)
    phases = [cispi(2(j - 1) / TRANSVERSE) for j = 1:TRANSVERSE]
    waves = stack(i -> wave((i - 1) * op.dx[1]), 1:nodes)
    old = ntuple(3) do c
        return [(c == 2) + AMPLITUDE * real(waves[c, i] * p) for i = 1:nodes, p in phases]
    end
    # The wave of a field, with all components in one vector.
    function amplitude(B)
        first_wave(c, i) = sum(j -> B[c][i, j] * conj(phases[j]), eachindex(phases))
        return [2 / TRANSVERSE * first_wave(c, i) for c = 1:3 for i = 1:nodes]
    end
    exact = (; atol = 1e-13, work_atol = 1e-13)
    projection = MixedHallProjectionWorkspace(op; free_current = walls)
    project_mixed_field!(old, map(copy, old), op, projection; exact...)
    old[1] .+= normal
    start, new = amplitude(old), map(similar, old)
    density, flow = ones(op.n), ntuple(c -> fill(c == 1 ? V : 0.0, op.n), 3)
    seconds = @elapsed for _ = 1:steps
        H._open_hall_rk4!(st, new, old, dt, density, flow, nothing, nothing, nothing, nothing)
        old, new = new, old
    end
    matrix, inside, outside = linear_problem(nodes, op.dx[1], ky, V, speeds, normal, walls)
    expected = outside * (exp(steps * dt * matrix) * (inside * start))
    energy(b) = sum(abs2, inside * b)
    finish = amplitude(old)
    return (;
        growth = maximum(real, eigvals(matrix)),
        predicted = energy(expected) / energy(start),
        measured = energy(finish) / energy(start),
        difference = sqrt(energy(finish - expected) / energy(expected)),
        milliseconds = 1e3 * seconds / steps,
    )
end

function report(name, wave, setting)
    r = compare(wave, setting)
    print(rpad(name, 42), "growth ", round(r.growth; sigdigits = 3))
    print("  energy ratio ", round(r.predicted; sigdigits = 6))
    print("  model ", round(r.measured; sigdigits = 6))
    print("  difference ", round(r.difference; sigdigits = 2))
    println("  ", round(r.milliseconds; digits = 1), " ms per step")
    return r.difference <= LIMIT
end

function main()
    passed = Bool[]
    println("Inflow at the left face and outflow at the right one")
    rng = Xoshiro(2)
    noise = Dict{Float64,Vector{ComplexF64}}()
    random(x) = get!(() -> randn(rng, ComplexF64, 3), noise, x)
    # The noise has waves of all lengths, and the short ones need short steps.
    flow = (; nodes = 41, length = 10.0, dt = 0.0125, steps = 1600)
    for V in (0.25, 1.5), ky in (0.5, 1.0), part in (0, 0.45, 0.5, 1)
        name = "V = $V, ky = $ky, s = $part V"
        push!(passed, report(name, random, (; flow..., ky, V, speeds = (part * V, 0.0))))
    end
    println("Packet that meets the left face")
    for (kx, ky) in ((1.0, 1.0), (1.0, 0.5), (2.0, 1.0)), V in (0.0, 0.2), s in (0.0, 0.5, 2.0)
        V > 0 && (kx, ky) != (1.0, 1.0) && continue
        k = hypot(kx, ky)
        # The wave i k × b = -|k| b runs against x with the group speed ky kx / |k| - V.
        shape = [-im * ky / k, im * kx / k, 1]
        packet(x) = shape .* exp(-((x - 15) / 3)^2 / 2 + im * kx * x)
        steps = round(Int, 30 / (ky * kx / k - V) / 0.05)
        setting = (; nodes = 161, length = 40.0, ky, V, speeds = (s, s), dt = 0.05, steps)
        push!(passed, report("V = $V, k = ($kx, $ky), s = $s", packet, setting))
    end
    println("Uniform normal field")
    # The field along x makes short waves faster, so the steps are shorter.
    fast = (; flow..., dt = flow.dt / 2, steps = 2 * flow.steps)
    for normal in (0.42, 0.9), ky in (0.5, 1.0)
        for V in (0.0, 1.5), part in (0.5, 1)
            V == 0 && part == 1 && continue
            speeds = (max(part * V, 0.1), max(part * V, 0.1))
            name = "Bx = $normal, V = $V, ky = $ky, s = $(speeds[1])"
            push!(passed, report(name, random, (; fast..., ky, V, speeds, normal)))
        end
        setting = (; fast..., ky, V = 0.0, speeds = (0.0, 0.1), normal, walls = (true, false))
        push!(passed, report("Bx = $normal, ky = $ky, wall at the left", random, setting))
    end
    all(passed) || error("the model differs from the linear solution by more than $LIMIT")
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
