# P20 / M037, serial CPU, Float64. Run without arguments:
#   julia --threads=1 --project=. benchmark/solid_torus_science.jl
# See docs/TOROIDAL_SOLID_POISSON.md for the comparisons and accuracy targets.
# Timings include compilation on first use. Peak memory belongs to the whole process.
using HybridPlasmaPIC, LinearAlgebra

function record(io, study, n, row)
    println(study, " ", n, " ", row)
    for (name, value) in pairs(row)
        println(io, study, '\t', n, '\t', name, '\t', value)
    end
    flush(io)
    all(isfinite, row) || error("nonfinite observation in $study at $n")
    return row
end

function measure(run, io, study, n)
    sample = @timed run()
    cost = (seconds = sample.time, allocated_bytes = sample.bytes, peak_bytes = Sys.maxrss())
    return record(io, study, n, merge(sample.value, cost))
end

function orders(errors, low, high)
    all(>(0), errors) || error("unresolved errors $errors")
    slopes = log2.(errors[1:end-1] ./ errors[2:end])
    all(s -> low < s < high, slopes) || error("unexpected orders $slopes for $errors")
    return slopes
end

# One free hat with value one at (3,0), zero on the rectangle [2,5] × [-1,1].
# Its gradient has magnitude 1 except in the right triangle, where it is 1/2.
# The revolved rectangle has volume 42π. The right triangle has volume 52π/3.
const VERTICES = [(3, 0), (2, -1), (5, -1), (5, 1), (2, 1)]
const FAN = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 2)]
const STIFFNESS = 42pi - (1 - 1 / 4) * 52pi / 3
fan() = ToroidalSolidGrid(VERTICES, FAN; R0 = 3)

function marker(weight, velocity)
    p = ParticleSet{3,Float64}(1; q = 2, m = 1 / 2)
    p.weight[1] = weight
    p.x[1][1], p.x[2][1], p.x[3][1] = 1 / 8, 1 / 2, 0
    for d = 1:3
        p.v[d][1] = velocity[d]
    end
    return p
end

function cartesian(p)
    r, z, turn = map(only, p.x)
    sine, cosine = sincospi(2turn)
    return [(3 + r) * cosine, (3 + r) * sine, z, map(only, p.v)...]
end

# In the top triangle λ = 1 - z, φ = qwλ/(εK), E_z = φ and λ'' = -q²wλ/(mεK).
# This weight makes the frequency one. The radial plane is free and crosses the turn seam.
function oscillator(steps)
    p = marker(STIFFNESS / 4, (1 / 8, -3 / 4, 0))
    st = init!(ToroidalSolidElectrostaticPIC(fan(), [p]; permittivity = 2))
    opening = toroidal_solid_diagnostics(st)
    span = 1 / 2
    for _ = 1:steps
        step!(st, span / steps)
        x, z = only(p.x[1]), only(p.x[2])
        -z < x < 2z && z < 1 || error("oscillator left the upper triangle")
    end
    d = toroidal_solid_diagnostics(st)
    d.step == steps && d.time == span && d.angular_momentum == opening.angular_momentum ||
        error("oscillator clock or angular momentum changed")
    x, y, z, vx, vy, vz = cartesian(p)
    transverse = maximum(abs, (x - (25 + span) / 8, y + 3span / 4, vx - 1 / 8, vy + 3 / 4))
    transverse < 1e-12 || error("Cartesian transverse drift $transverse")
    position = abs(z - (1 - cos(span) / 2))
    speed = abs(vz - sin(span) / 2)
    field = abs(st.potential[1] - cos(span) / 8)
    return (; position, speed, field, transverse)
end

# Check the nonlinear equilibrium by a scalar bracket. With S = ΣR_i the physical centroid
# has R = (S² + ΣR_i²)/(4S) and λ = (S + 3)/(4S), by integrating the linear and quadratic
# monomials over a triangle. This construction reads no mesh geometry from the solver.
const ION = (q = 1, m = 2, temperature = 1 / 2, reference_density = 1, angular_velocity = 1 / 4)
const COUNTER = merge(ION, (q = -1, m = 1 / 2, angular_velocity = -1 / 2))

function nonlinear_equilibrium()
    laws = (ION, merge(COUNTER, (angular_velocity = 0, reference_density = 1 / 2)))
    function source(phi)
        charge = 0.0
        for (triangle, area) in zip(FAN, (1.5, 2.0, 1.5, 1.0))
            radii = map(i -> VERTICES[i][1], triangle)
            s = sum(radii)
            radius = (s^2 + sum(abs2, radii)) / (4s)
            hat = (s + 3) / (4s)
            volume = 2pi * area * s / 3
            for law in laws
                kinetic = law.m * law.angular_velocity^2 * (radius^2 - 9) / 2
                factor = exp((kinetic - law.q * hat * phi) / law.temperature)
                charge += law.q * law.reference_density * volume * hat * factor
            end
        end
        return charge
    end
    # The source is strictly decreasing, so the unscreened potential bounds the root.
    residual(phi) = 2 * STIFFNESS * phi - source(phi)
    lo, hi = 0.0, source(0.0) / (2 * STIFFNESS)
    residual(lo) < 0 < residual(hi) || error("missing nonlinear root bracket")
    for _ = 1:60
        mid = (lo + hi) / 2
        lo, hi = residual(mid) < 0 ? (mid, hi) : (lo, mid)
    end
    root = (lo + hi) / 2
    seed = toroidal_solid_rotating_equilibrium(fan(), laws; permittivity = 2, rtol = 1e-11)
    potential = first(seed.potential)
    seed.iterations > 0 && all(iszero, seed.potential[2:end]) || error("invalid Newton state")
    relative = abs(potential / root - 1)
    load = abs(Float64(first(seed.charge)) / source(root) - 1)
    return (; root, potential, relative, load, iterations = seed.iterations)
end

function square(n)
    vertices = [(2 + 2i / n, -1 + 2j / n) for j = 0:n for i = 0:n]
    triangles = NTuple{3,Int}[]
    for j = 0:(n-1), i = 1:n
        a = i + (n + 1) * j
        b = a + n + 1
        push!(triangles, (a, a + 1, b + 1), (a, b + 1, b))
    end
    return ToroidalSolidGrid(vertices, triangles; R0 = 3)
end

function rotating_moments(p, law)
    # For each species n = exp(a(R²-9)). Integrate n and nR² over 2πR dR dz exactly.
    a = law.m * law.angular_velocity^2 / (2 * law.temperature)
    edge(r) = exp(a * (r^2 - 9))
    number = 2pi / a * (edge(4) - edge(2))
    moment(r) = (r^2 - 1 / a) * edge(r)
    spin = law.m * law.angular_velocity * 2pi / a * (moment(4) - moment(2))
    angular = pressure = hoop = fourth = 0.0
    for i in eachindex(p.weight)
        r, w = 3 + p.x[1][i], p.weight[i]
        sine, cosine = sincospi(2 * p.x[3][i])
        vx, vy, vz = map(v -> v[i], p.v)
        radial, azimuthal = cosine * vx + sine * vy, cosine * vy - sine * vx
        angular += law.m * w * r * azimuthal
        fourth += w * (radial^2 + (azimuthal - law.angular_velocity * r)^2 + vz^2)^2
        # The radial component of stationary momentum balance tested against
        # ξ = (R-2)(4-R). The boundary term vanishes and the electric field is zero.
        pressure += law.m * w * radial^2 * (6 - 2r)
        hoop += law.m * w * azimuthal^2 * (r - 2) * (4 - r) / r
    end
    count = sum(p.weight)
    thermal = law.temperature * number
    pressure < -thermal / 4 && hoop > thermal / 4 || error("unresolved radial force terms")
    # Three Hermite nodes integrate the fourth moment exactly in each dimension.
    kurtosis = abs(fourth / (15 * count * (law.temperature / law.m)^2) - 1)
    return (
        number = abs(count / number - 1),
        spin = abs(angular / spin - 1),
        balance = abs(pressure + hoop) / thermal,
        kurtosis = kurtosis,
    )
end

function equilibrium(n)
    laws = (ION, COUNTER)
    seed = toroidal_solid_rotating_equilibrium(square(n), laws; toroidal_samples = 3)
    all(iszero, seed.potential) && all(iszero, seed.charge) || error("broken charge symmetry")
    a, b = map(rotating_moments, Tuple(seed.species), laws)
    return (
        number = max(a.number, b.number),
        spin = max(a.spin, b.spin),
        balance = max(a.balance, b.balance),
        kurtosis = max(a.kurtosis, b.kurtosis),
    )
end

# In unit μ, e and n, I = R B_phi obeys ∂t B_phi = ∂z(I²)/R³. For I = 1 + (1-r²)³/2
# on the unit disk r² = (R-3)² + z², integration by parts gives
# d/dt ∫ z B_phi dA = -∫ [(1-r²)³ + (1-r²)⁶/4]/R³ dA at t = 0.
# Integrate the even powers of r cos(theta)/3 in the expansion of R⁻³. The radial integral
# of r^(2j+1)(1-r²)^m is j!m!/(2(j+m+1)!). Successive terms decrease by at least a factor 9.
function hall_integral(m)
    term = pi / (27 * (m + 1))
    total = term
    for j = 0:16
        term *= (2j + 3) * (j + 2) / (18 * (j + 1) * (j + m + 2))
        total += term
    end
    return total
end

# Integrate a unit 1/R toroidal field and its height on the represented triangle.
const POINTS = [(2 / 3, 1 / 6, 1 / 6), (1 / 6, 2 / 3, 1 / 6), (1 / 6, 1 / 6, 2 / 3)]

function bump(t, cell)
    vertices = map(i -> Float64.(t.meridian[i]), cell)
    x, z = first.(vertices), last.(vertices)
    area = ((x[2] - x[1]) * (z[3] - z[1]) - (x[3] - x[1]) * (z[2] - z[1])) / 2
    area > 0 || error("nonpositive area")
    weight = height = 0.0
    for shape in POINTS
        flux = area / (3 * (3 + sum(shape .* x)))
        weight += flux
        height += flux * sum(shape .* z)
    end
    r2 = (sum(x) / 3)^2 + (sum(z) / 3)^2
    return weight * (1 + (1 - r2)^3 / 2), height / weight
end

function hall(n)
    mesh = ToroidalSolidGrid((n, 4n); R0 = 3, a = 1)
    topology = toroidal_solid_topology(mesh)
    # Polygon area times the path length of its centroid.
    volume = 3pi * 4n * sinpi(2 / (4n))
    abs(Float64(sum(topology.volume)) / volume - 1) < 1e-13 || error("wrong revolved volume")
    load = [bump(topology, cell) for cell in topology.triangles]
    st = ToroidalSolidHall(mesh; toroidal_flux = first.(load))
    start = toroidal_solid_hall_fields(st).toroidal_flux
    # Difference the rational cochains before conversion. Remove the leading forward
    # difference error and check time sensitivity separately from the mesh error.
    h = 2.0^-15
    function slope(interval)
        f = toroidal_solid_hall_fields(step!(st, h))
        sum(f.toroidal_flux) == sum(start) && all(iszero, f.poloidal_flux) ||
            error("toroidal flux or symmetry lost")
        return dot(last.(load), Float64.(f.toroidal_flux .- start)) / interval
    end
    first_rate, second_rate = slope(h), slope(2h)
    exact = -hall_integral(3) - hall_integral(6) / 4
    rate = 2 * first_rate - second_rate
    return (;
        rate,
        exact,
        relative = abs(rate / exact - 1),
        time_sensitivity = abs((first_rate - second_rate) / exact),
    )
end

# A dense five-coefficient reference for a single live ion. Use physical (R,Z) vertices,
# solve for the affine shape functions, and integrate Ampère by testing B against curl W.
# The unknowns are ψ, four fluxes and six Cartesian phase coordinates. In particular the
# reference advances all three velocities without a canonical-momentum reconstruction.
function basis(nodes, gradient, shape, radius)
    w, curl = zeros(3, 5), zeros(3, 5)
    w[2, 1] = shape[1] / radius
    rx, rz = gradient[1, :]
    curl[1, 1], curl[3, 1] = -rz / radius, rx / radius
    for i = 2:3
        k = nodes[i]
        dx, dz = gradient[i, :]
        w[1, k] = shape[1] * dx - shape[i] * rx
        w[3, k] = shape[1] * dz - shape[i] * rz
        curl[2, k] = 2 * (rz * dx - rx * dz)
    end
    return w, curl
end

function dense_reference()
    volume, mass = zeros(5), zeros(5, 5)
    cells = map(FAN) do nodes
        vertices = [VERTICES[i] for i in nodes]
        affine = [ones(3) first.(vertices) last.(vertices)]'
        area = det(affine) / 2
        coefficients = inv(affine)
        gradient = coefficients[:, 2:3]
        samples = map(POINTS) do lambda
            shape = collect(lambda)
            radius = dot(affine[2, :], shape)
            w, curl = basis(nodes, gradient, shape, radius)
            dv = 2pi * radius * area / 3
            mass .+= dv * (w' * w)
            for i = 1:3
                volume[nodes[i]] += dv * shape[i]
            end
            return (; radius, shape, dv, w, curl)
        end
        weight = area * sum(p -> 1 / p.radius, samples) / 3
        return (; nodes, coefficients, gradient, samples, weight)
    end
    return (; cells, volume, mass = cholesky(Symmetric(mass)))
end

function magnetic(state, cell, k, curl, radius)
    b = state[1] * curl[:, 1]
    b[2] = state[1+k] / (cell.weight * radius)
    return b
end

# Non-unit charge and permeability separate the two current contributions. The background
# keeps the density positive in elements outside the support of this one orbit.
const QION = 2.0
const WEIGHT = 2.0
const MU = 1.5
const BACKGROUND = 0.75

function dense_rate(ref, state)
    x, y, z, vx, vy, vz = state[6:11]
    radius = hypot(x, y)
    cosine, sine = x / radius, y / radius
    velocity = [cosine * vx + sine * vy, cosine * vy - sine * vx, vz]
    # The upper element is (axis, upper right, upper left) throughout this experiment.
    top = ref.cells[3]
    shape = top.coefficients * [1.0, radius, z]
    minimum(shape) > 0 || error("reference ion left the upper triangle")
    w, curl = basis(top.nodes, top.gradient, shape, radius)
    b = magnetic(state, top, 3, curl, radius)
    density = fill(BACKGROUND, 5)
    for i = 1:3
        k = top.nodes[i]
        density[k] += QION * WEIGHT * shape[i] / ref.volume[k]
    end
    current = -QION * WEIGHT * (w' * velocity)
    for (k, cell) in enumerate(ref.cells), p in cell.samples
        field = magnetic(state, cell, k, p.curl, p.radius)
        current .+= p.dv / MU * (p.curl' * field)
    end
    relative = ref.mass \ current
    load = zeros(5)
    for (k, cell) in enumerate(ref.cells), p in cell.samples
        field = magnetic(state, cell, k, p.curl, p.radius)
        charge = sum(i -> p.shape[i] * density[cell.nodes[i]], 1:3)
        load .+= p.dv / charge * (p.w' * cross(p.w * relative, field))
    end
    e = ref.mass \ load
    # The free edges go from the axis to the corners. Wall voltages vanish.
    induction = [e[k] - e[l] for (_, k, l) in FAN]
    ar, at, az = QION * (w * e + cross(velocity, b))
    return [-e[1], induction..., vx, vy, vz, cosine * ar - sine * at, sine * ar + cosine * at, az]
end

const SPAN = 1 / 4

function integrate(ref, start, steps)
    state = copy(start)
    h = SPAN / steps
    for _ = 1:steps
        k1 = dense_rate(ref, state)
        k2 = dense_rate(ref, state + h / 2 * k1)
        k3 = dense_rate(ref, state + h / 2 * k2)
        k4 = dense_rate(ref, state + h * k3)
        state += h / 6 * (k1 + 2k2 + 2k3 + k4)
    end
    return state
end

function hybrid_start(start)
    p = ParticleSet{3,Float64}(1; q = QION, m = 1)
    p.weight[1] = WEIGHT
    p.x[1][1], p.x[2][1], p.x[3][1] = start[6] - 3, start[8], 0
    for i = 1:3
        p.v[i][1] = start[8+i]
    end
    return ToroidalSolidHybridPIC(
        fan(),
        p;
        poloidal_flux = [start[1]; zeros(4)],
        toroidal_flux = start[2:5],
        permeability = MU,
        background_charge_density = BACKGROUND,
    )
end

function hybrid_endpoint(st)
    f = toroidal_solid_hybrid_snapshot(st)
    cochains = [first(f.poloidal_flux); f.toroidal_flux]
    return [Float64.(cochains); cartesian(only(f.ions))]
end

function hybrid(steps, start, reference)
    st = hybrid_start(start)
    initial = toroidal_solid_diagnostics(st)
    for _ = 1:steps
        step!(st, SPAN / steps)
    end
    final = toroidal_solid_diagnostics(st)
    final.step == steps && final.time == SPAN || error("live ion clock differs")
    initial.canonical_toroidal_momentum == final.canonical_toroidal_momentum ||
        error("live ion canonical momentum changed")
    abs(final.cumulative_work.ion_work) > 1e-6 || error("unresolved ion work")
    delta = hybrid_endpoint(st) - reference
    return (field = maximum(abs, delta[1:5]), orbit = maximum(abs, delta[6:11]))
end

function restart(start)
    mktempdir() do dir
        st = step!(hybrid_start(start), SPAN / 8)
        path = joinpath(dir, "hybrid.bin")
        saved = @timed save_checkpoint(path, st)
        other = hybrid_start(start)
        loaded = @timed load_checkpoint!(other, path)
        for run in (st, other)
            step!(run, SPAN / 8)
        end
        isequal(hybrid_endpoint(st), hybrid_endpoint(other)) &&
            isequal(toroidal_solid_diagnostics(st), toroidal_solid_diagnostics(other)) ||
            error("live ion continuation differs")
        return (
            save_seconds = saved.time,
            restore_seconds = loaded.time,
            save_bytes = saved.bytes,
            restore_bytes = loaded.bytes,
            file_bytes = filesize(path),
        )
    end
end

function live_study(io)
    ref = dense_reference()
    flux = [3.0, 2.75, 3.5, 3.25] .* [cell.weight for cell in ref.cells]
    start = [0.25; flux; 25 / 8; 0.0; 1 / 2; 1 / 4; -5 / 8; 1 / 8]
    # Remove the first-order bias of the forward difference of the Cartesian velocity.
    acceleration(h) = (hybrid_endpoint(step!(hybrid_start(start), h)) - start)[9:11] / h
    h = 2.0^-16
    observed = 2 * acceleration(h / 2) - acceleration(h)
    exact = dense_rate(ref, start)[9:11]
    force = maximum(abs, observed - exact)
    candidate = integrate(ref, start, 256)
    reference = integrate(ref, start, 512)
    difference = maximum(abs, candidate - reference)
    field_change = maximum(abs, (reference - start)[1:5])
    velocity_change = maximum(abs, (reference - start)[9:11])
    record(io, :reference, 512, (; force, difference, field_change, velocity_change))
    minimum((field_change, velocity_change)) > 1e-4 || error("unresolved coupled evolution")
    force < 5e-8 || error("wrong live ion acceleration")
    rows = [measure(() -> hybrid(n, start, reference), io, :live, n) for n in (4, 8, 16)]
    for key in (:field, :orbit)
        errors = [row[key] for row in rows]
        println(key, " orders ", orders(errors, 3.25, 4.75))
        100 * difference < last(errors) < 5e-6 || error("live ion $key error $errors")
    end
    measure(() -> restart(start), io, :restart, 8)
    return nothing
end

function study(io)
    println(io, "study\tresolution\tquantity\tvalue")
    println(io, "environment\t1\tjulia\t", VERSION)
    println(io, "environment\t1\tthreads\t", Threads.nthreads())
    println(io, "environment\t1\tcommit\t", get(ENV, "GITHUB_SHA", "unspecified"))
    println(io, "environment\t1\tcpu\t", Sys.CPU_NAME)

    root = measure(nonlinear_equilibrium, io, :charged, 1)
    max(root.relative, root.load) < 1e-9 || error("nonlinear equilibrium differs")
    errors = Float64[]
    for n in (4, 8, 16)
        r = measure(() -> oscillator(n), io, :oscillator, n)
        push!(errors, max(r.position, r.speed, r.field))
        last(errors) < (1 / (2n))^2 / 16 || error("oscillator error $errors")
    end
    println("oscillator orders ", orders(errors, 1.9, 2.1))

    rows = [measure(() -> equilibrium(n), io, :rotation, n) for n in (2, 4, 8)]
    all(r -> r.kurtosis < 1e-11, rows) || error("thermal fourth moment differs")
    for key in (:number, :spin, :balance)
        errors = [row[key] for row in rows]
        println(key, " orders ", orders(errors, 1.5, Inf))
        last(errors) < (key === :balance ? 0.04 : 0.02) || error("rotation $key error $errors")
    end

    rows = [measure(() -> hall(n), io, :hall, n) for n in (2, 4, 6)]
    all(r -> r.rate < 0 && r.time_sensitivity < 0.01, rows) || error("Hall rate unresolved")
    errors = [r.relative for r in rows]
    errors[1] > errors[2] > errors[3] > 0 || error("nondecreasing Hall error $errors")
    exponent = log(errors[1] / errors[3]) / log(3)
    println("Hall order ", exponent)
    exponent > 1 && errors[3] < 0.10 || error("Hall error $errors")

    live_study(io)
    println(io, "study\t1\tcompleted\t1")
    println("Solid torus CPU checks passed")
end

isempty(ARGS) || error("this study takes no arguments")
mkpath("results")
open(study, joinpath("results", "solid_torus_science.tsv"), "w")
