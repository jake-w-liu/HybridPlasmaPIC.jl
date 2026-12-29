# Ions, magnetic flux and electron pressure on the toroidal annulus. Both walls conduct and hold
# back the electrons, which exchange heat with reservoirs there.
using HybridPlasmaPIC, LinearAlgebra, Random, Test
# The code of this file runs too rarely to be worth optimizing. Loops and vectors avoid compiled
# code for each mesh, function and array type.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

const SHAPE = (; elongation = 1.5, Z0 = 0.5, vertical_shift = 0.25, radial_shift = 0.25)
annulus(triangularity = 0.0) =
    ToroidalAnnulusGrid((3, 5, 3); R0 = 3.0, r_inner = 0.5, r_outer = 1.0, SHAPE..., triangularity)
const NODES = CartesianIndices((3, 5, 3))
const WALLS = (1:3:43, 3:3:45) # The numbers of the nodes on each wall.
row(a, k) = [a[1][k], a[2][k], a[3][k]]
function place(mesh, k)
    (i, j, l), (xi, u, v) = Tuple(NODES[k]), mesh.op.coordinates
    return collect(to_cartesian(mesh, (xi[i], u[j], v[l])))
end
# test/meshes compares the volumes, areas and frames with the documented map.
volumes(mesh) = [Float64(H._tah_volume(mesh, node)) for node in vec(NODES)]
function outward(mesh, k)
    return (NODES[k][1] == 1 ? -1 : 1) * collect(Float64.(H._tah_area_vector(mesh, NODES[k])))
end

# The flux density J*dual*v of the vector v(k) at each node k.
function density(mesh, v)
    metric = H._tah_metric(mesh)
    result = (zeros(3, 5, 3), zeros(3, 5, 3), zeros(3, 5, 3))
    for (k, node) in enumerate(NODES)
        section, turn = H._tah_node(metric, H._ExactNumber(), node)
        along = H._tah_components(section.dual, turn, Q.(v(k)))
        foreach(c -> result[c][node] = section.J * along[c], 1:3)
    end
    return result
end
# That of a magnetic field that is given in space.
flux(mesh, field) = density(mesh, k -> field(place(mesh, k)...))

# This field has the current (0, 0, 1/4) and the divergence 1/16. Its products with the metric
# are quadratic in r and have two harmonics, so the discrete curl and gradient are exact between
# the walls.
curled(x, y, z) = [x / 16 - y / 8, y / 16 + x / 8, 1 - z / 16]
uneven(x, y, z) = 1 / 4 + z / 32 + (x^2 + y^2) / 64

const BATH = (; number_density = 0.25, heat_capacity = 2.0, initial_temperature = 2.0)
const PROFILE = [0.25 + j / 16 + k / 32 for j = 1:5, k = 1:3]

# Electrons come from a finite bath inside and from a pressure profile outside. Every test uses
# these two kinds of reservoirs, because the model is compiled again for each other pair.
function plasma(mesh = annulus(); field = curled, pressure = uneven, tracers = false, options...)
    ions = [ParticleSet{3,Float64}(30; q = k, m = 2k - 1) for k = 1:2]
    for (k, p) in enumerate(ions)
        load_toroidal_annulus_cold!(p, mesh; number_density = 1 / k)
        foreach(c -> p.v[c] .= cos.((c + k) .* (1:30)) ./ 8, 1:3)
    end
    if tracers
        ions[2].weight .= 0
        # The fastest waves need much shorter steps than an orbit. In a dense plasma they are slow,
        # so they do not amplify the rounding errors of the current.
        ions[1].weight .*= 64
        foreach(v -> v .= 0, ions[1].v)
    end
    beta0, pe0 = flux(mesh, field), zeros(3, 5, 3)
    foreach(k -> pe0[k] = pressure(place(mesh, k)...), 1:45)
    reservoirs = (; pressure_reservoir = (BATH, PROFILE), div_atol = 1.0)
    st = ToroidalAnnulusHybridPIC(mesh, ions; beta0, pe0, reservoirs..., options...)
    return init!(st, ions), ions
end

# Trilinear weights of all nodes for one marker. Distances along the angles are periodic.
function stamp(mesh, p, i)
    hats = map(1:3) do d
        distance = p.x[d][i] .- mesh.op.coordinates[d]
        d == 1 || (distance = distance - round.(distance))
        return max.(1 .- abs.(distance) ./ mesh.dx[d], 0)
    end
    return [hats[1][i[1]] * hats[2][i[2]] * hats[3][i[3]] for i in vec(NODES)]
end

# The electron volume that enters through each node of a wall.
inflow(mesh, ue, wall) = [max(-dot(row(ue, k), outward(mesh, k)), 0) for k in wall]

# The derivative of the trigonometric interpolation between n angles.
angular(n) = [j == k ? 0.0 : pi * (-1)^(j - k) / sinpi((j - k) / n) for j = 1:n, k = 1:n]
const SLOPES = ([-4.0 4 0; -2 0 2; 0 -4 4], angular(5), angular(3))
# Across the half cell of a wall, the slope of a quantity that vanishes on the face of the wall is
# its mean value on the two nearest nodes over the thickness 1/8, with a sign.
const CLOSED = ([4.0 4 0; -2 0 2; 0 -4 -4], SLOPES[2:3]...)
# The derivative along the axis c.
function slope(a, c, slopes)
    result = zeros(45)
    for k = 1:45, m = 1:size(slopes[c], 1)
        other = CartesianIndex(ntuple(axis -> axis == c ? m : NODES[k][axis], 3))
        result[k] += slopes[c][NODES[k][c], m] * a[other]
    end
    return result
end

@testset "Fields and powers follow from the ions, the flux and the pressure" begin
    mesh = annulus()
    st, ions = plasma(mesh)
    d, V = toroidal_annulus_diagnostics(st, ions), volumes(mesh)
    (; n, Ji, ui, B, J, gradp, ue, E, Ecov, pe) = d.fields
    markers = map(collect(Iterators.product(1:30, ions))) do (i, p)
        x = to_cartesian(mesh, ntuple(c -> p.x[c][i], 3))
        (; p.q, p.m, w = p.weight[i], x = [x...], v = row(p.v, i), stamp = stamp(mesh, p, i))
    end
    charge = sum(s -> s.q * s.w * s.stamp, markers) ./ V
    @test vec(n) ≈ charge rtol = 1e-14
    for k = 1:45
        x, inside = place(mesh, k), NODES[k][1] == 2
        flow = sum(s -> s.q * s.w * s.stamp[k] * s.v, markers) / V[k]
        current = inside ? [0, 0, 1 / 4] : row(J, k)
        gradient = inside ? [x[1] / 32, x[2] / 32, 1 / 32] : row(gradp, k)
        electrons = (flow - current) / charge[k]
        ohm = -cross(electrons, curled(x...)) - gradient / charge[k]
        got = stack([row(a, k) for a in (Ji, ui, B, J, gradp, ue, E)])
        ion = flow / charge[k]
        @test got ≈ [flow ion curled(x...) current gradient electrons ohm] atol = 1e-13
    end

    power, tolerance = d.last_endpoint, 1e-12
    total(a, b) = sum(k -> V[k] * dot(row(a, k), row(b, k)), 1:45)
    push = sum(s -> s.q * s.w * dot(s.v, [dot(s.stamp, vec(E[c])) for c = 1:3]), markers)
    @test power.kinetic_power ≈ push rtol = tolerance
    @test power.particle_work ≈ push rtol = tolerance
    @test power.grid_work ≈ total(Ji, E) rtol = tolerance
    @test power.current_work ≈ total(J, E) rtol = tolerance
    @test power.pressure_work ≈ total(ue, gradp) rtol = tolerance
    trace, targets = d.grid_boundary_trace, (fill(0.5, 15), vec(PROFILE))
    for (face, wall) in enumerate(WALLS)
        through(a) = [dot(row(a, k), outward(mesh, k)) for k in wall]
        entering = inflow(mesh, ue, wall)
        @test power.nu[face] ≈ maximum(entering ./ V[wall]) rtol = tolerance
        source = dot(entering, targets[face] - pe[wall]) * 3 / 2
        @test power.thermal_controller[face] ≈ source rtol = tolerance
        @test trace.ion_charge[face] ≈ sum(through(Ji)) rtol = tolerance
        @test trace.total_current[face] ≈ sum(through(J)) atol = tolerance
        @test trace.electron_number[face] ≈ dot(n[wall], through(ue)) rtol = tolerance
        @test abs(trace.current_closure_defect[face]) < tolerance
    end
    # Nothing else passes through a wall, so with these powers each reservoir of energy balances.
    for name in propertynames(power)
        endswith(string(name), "defect") && @test abs(getproperty(power, name)) < tolerance
    end
    jacobian = [15 * V[k] / (NODES[k][1] == 2 ? 1 / 4 : 1 / 8) for k = 1:45]
    divergence = sum(c -> slope(d.beta[c], c, SLOPES), 1:3) ./ jacobian
    @test power.divergence ≈ maximum(abs, divergence) rtol = tolerance
    # The relative tolerance refers to the largest divergence of a flux of this size.
    largest = sum(c -> opnorm(SLOPES[c], Inf) * maximum(abs, d.beta[c]), 1:3)
    relative = Float64(power.divergence_tolerance - 1) / sqrt(eps())
    @test 1 <= relative * minimum(jacobian) / largest <= 2

    # On the face of a wall the tangential field and the flux of the electrons vanish.
    rates = st.work.endpoint_rate
    # The rows of this matrix are the gradients of the coordinates, so the columns of its inverse
    # are the directions along them.
    units = [density(mesh, k -> [i == 1, i == 2, i == 3]) for i = 1:3]
    gradients(k) = [units[i][c][k] / jacobian[k] for c = 1:3, i = 1:3]
    along = stack(k -> inv(gradients(k))' * row(E, k), 1:45)
    @test stack(k -> row(Ecov, k), 1:45) ≈ along atol = 1e-13
    curl(a, b) = slope(Ecov[b], a, CLOSED) - slope(Ecov[a], b, CLOSED)
    for (rate, (a, b)) in zip(rates.beta, ((2, 3), (3, 1), (1, 2)))
        @test vec(rate) ≈ curl(a, b) atol = 1e-12
    end
    streams = density(mesh, k -> row(ue, k))
    compression = sum(c -> slope(streams[c], c, CLOSED), 1:3) ./ jacobian
    heated = zeros(45)
    for (face, wall) in enumerate(WALLS)
        heated[wall] = inflow(mesh, ue, wall) ./ V[wall] .* (targets[face] - pe[wall])
    end
    advected = [dot(row(ue, k), row(gradp, k)) for k = 1:45]
    @test vec(rates.pe) ≈ heated - advected - 5 / 3 * vec(pe) .* compression atol = 1e-12

    exact(s) = Q(s.m) * Q(s.w)
    @test d.number == [sum(Q, p.weight) for p in ions] && d.charge == [1, 2] .* d.number
    @test [d.momentum...] == sum(s -> exact(s) * Q.(s.v), markers)
    spin = sum(s -> s.m * s.w * cross(s.x, s.v)[3], markers)
    @test d.mechanical_axial_angular_momentum ≈ spin rtol = tolerance
    kinetic = sum(s -> exact(s) * sum(abs2, Q.(s.v)) / 2, markers)
    @test d.energy.kinetic == kinetic && d.energy.total == sum(Tuple(d.energy)[1:3])
    @test d.energy.magnetic ≈ total(B, B) / 2 rtol = tolerance
    @test d.energy.electron ≈ dot(V, vec(pe)) * 3 / 2 rtol = tolerance
    @test abs(d.snapshot_metric_energy_defect) < tolerance
    @test abs(d.deposited_charge_defect) < tolerance
    @test d.minimum_density == minimum(n)
    # The section r encloses this volume, and the trapezoidal rule in r adds a little to it.
    enclosed(r) = 2pi^2 * 1.5 * r^2 * (3 + r / 4)
    @test d.represented_nominal_volume ≈ enclosed(1) - enclosed(0.5) rtol = tolerance
    @test d.quadrature_volume_defect ≈ pi^2 * 1.5 / 4 * 0.5 * 0.25^2 rtol = tolerance
    # The toroidal field is R/8. The flux out of a closed torus is that of the divergence.
    @test d.cross_section_flux.toroidal ≈ fill(sum(V) / 16pi, 3) rtol = tolerance
    @test d.cross_section_flux.radial ≈ [enclosed(r) / 16 for r in mesh.r] rtol = tolerance
    # The diagnostics are copies, so writing into them does not change the model.
    foreach(a -> fill!(a, 0), (d.beta..., pe, d.geometry.r, d.geometry.R))
    @test toroidal_annulus_diagnostics(st, ions).energy == d.energy
end

@testset "Tracers gyrate in a steady uniform field" begin
    mesh = annulus(0.25)
    function orbit_error(h)
        uniform = (; field = (x, y, z) -> [0, 0, 2], pressure = (x, y, z) -> 0.25)
        st, ions = plasma(mesh; tracers = true, uniform...)
        p = ions[2]
        # Half of the tracers start on each seam, and some of them cross it.
        copyto!(p.x[2], [zeros(15); ones(15) ./ 3])
        copyto!(p.x[3], [ones(15) ./ 3; ones(15)])
        init!(st, ions)
        places() = stack(i -> [to_cartesian(mesh, ntuple(c -> p.x[c][i], 3))...], 1:30)
        start, v = places(), stack(p.v; dims = 1)
        d = toroidal_annulus_diagnostics(st, ions)
        lengths = (; R0 = 3.0, r_inner = 0.5, r_outer = 1.0)
        shape = (; SHAPE..., lengths..., triangularity = 0.25, orientation = -1)
        @test shape == NamedTuple{keys(shape)}(d.geometry)
        # The section r of this shape encloses the volume 3*pi^2*r^2*(3 + (1/4 + 1/16)*r).
        @test d.represented_nominal_volume ≈ 3pi^2 * (53 / 16 - 101 / 128) rtol = 1e-14
        step!(st, ions, h)
        # The charge 2 and the mass 3 turn vx + i*vy by the angle -4/3 in unit time.
        z, w = -4im / 3 * h, v[1, :] + im * v[2, :]
        turned = (1 + z + z^2 / 2 + z^3 / 6 + z^4 / 24) * w
        @test stack(p.v; dims = 1) ≈ [real(turned)'; imag(turned)'; v[3, :]'] rtol = 1e-14
        @test all(x -> 0 <= x < 1, [p.x[2]; p.x[3]])
        @test maximum(p.x[2]) > 0.99 && maximum(p.x[3]) > 0.99
        arc = (cis(-4 / 3 * h) - 1) / (-4im / 3) * w
        # The flux through a poloidal section is that of the ring between its ends.
        rings = 2pi * (mesh.R[3, :] .^ 2 - mesh.R[1, :] .^ 2)
        @test d.cross_section_flux.poloidal ≈ rings rtol = 1e-14
        return norm(places() - start - [real(arc)'; imag(arc)'; h * v[3, :]'])
    end
    @test orbit_error(1 / 4) / orbit_error(1 / 8) ≈ 2^5 rtol = 0.1
end

# The integral of a power over a step from its four stages.
function integral(report, value)
    stages, total = report.stages, zero(Q)
    for i = 1:4
        total += (1, 2, 2, 1)[i] // 6 * value(stages[i])
    end
    return Q(report.dt) * total
end

@testset "A step has fourth order and books every energy" begin
    function run(h, count)
        st, ions = plasma()
        foreach(_ -> step!(st, ions, h), 1:count)
        return st, ions
    end
    # The fastest waves turn by a small angle in this time.
    h = 2.0^-7
    whole, halves, half, quarters = run(h, 1), run(h / 2, 2), run(h / 2, 1), run(h / 4, 2)
    function parts(st, ions)
        groups = (st.beta, (st.fields.pe,), ions[1].v, ions[2].x)
        return [vcat(map(vec, group)...) for group in groups]
    end
    distances(a, b) = map(norm, parts(a...) - parts(b...))
    for (coarse, fine) in zip(distances(whole, halves), distances(half, quarters))
        @test coarse / fine ≈ 2^5 rtol = 0.05
    end
    # Each energy changes by the integral of its power. The error is of fifth order in the
    # quadratic energies. The thermal energy is linear in the pressure and has no error.
    kinetic, magnetic, thermal =
        map(enumerate((:kinetic_power, :magnetic_power, :thermal_power))) do (i, power)
            return map((whole, half)) do (st, _)
                (; before, after) = report = st.last_report
                return after[i] - before[i] - integral(report, r -> getproperty(r, power))
            end
        end
    @test kinetic[1] / kinetic[2] ≈ 2^5 rtol = 0.1
    @test abs(magnetic[1]) > 2^5 * abs(magnetic[2]) && maximum(abs, thermal) < 1e-12

    st, ions = halves
    report, first_step = st.last_report, half[1]
    d = toroidal_annulus_diagnostics(st, ions)
    @test (d.time, d.step, d.last_dt) == (h, 2, h / 2) && d.accounting_defect == 0
    controller(r) = sum(r.thermal_controller)
    @test d.cumulative_controller_work == first_step.controller_work + integral(report, controller)
    @test d.cumulative_stage_defect == first_step.stage_defect + report.stage_defect
    @test d.cumulative_rk_defect == first_step.rk_defect + report.rk_defect
    # The inner bath pays for the electrons that it heats.
    bath, opening = d.pressure_bath, first_step.pressure_bath.energy
    paid = integral(report, r -> r.thermal_controller[1])
    @test bath.initial_energy == (4, 0) && bath.remaining_energy == (opening[1] - paid, 0)
    @test bath.temperature == (bath.remaining_energy[1] / 2, nothing)
    @test bath.last_work_to_plasma == (paid, 0)
    @test bath.cumulative_work_to_plasma == (4 - bath.remaining_energy[1], 0)
    @test bath.combined_energy == d.energy.total + bath.remaining_energy[1]
    @test bath.combined_initial_energy == d.initial_energy + 4
    external = d.cumulative_controller_work - bath.cumulative_work_to_plasma[1]
    @test bath.cumulative_external_controller_work == external
    @test bath.combined_accounting_defect == 0
    # The face of a conducting wall keeps its flux. The node there is a mean over half a cell. It
    # follows the field, but neither its sum over the wall nor the divergence changes.
    normal, start = flux(annulus(), curled)[1], first_step.last_report.stages[1]
    for (face, wall) in zip(d.normal_flux_data, WALLS)
        @test [face...] == normal[wall]
        @test maximum(abs, st.beta[1][wall] - normal[wall]) > h / 300
        @test sum(st.beta[1][wall]) ≈ sum(normal[wall]) rtol = 1e-13
    end
    @test d.last_endpoint.divergence ≈ start.divergence rtol = 1e-12
end

@testset "A wall without a reservoir exchanges no heat" begin
    st, _ = plasma(; pressure_reservoir = (nothing, PROFILE))
    (; nu, thermal_controller, balance_defect) = st.last_endpoint
    @test nu[1] == thermal_controller[1] == 0 && nu[2] > 0
    @test abs(balance_defect) < 1e-12
end

# In one very short step the plasma stays as it is, and RK4 multiplies the distance of the bath
# from its equilibrium by the polynomial of the exponent z.
@testset "A finite bath relaxes to the pressure of the plasma" begin
    mesh, h = annulus(), 2.0^-34
    st, ions = plasma(mesh)
    entering = inflow(mesh, st.fields.ue, WALLS[1]) * 3 / 2
    function relax(z, parts; options...)
        heat_capacity = 0.5 * sum(entering) * h / (parts * z)
        bath = (; number_density = 0.5, heat_capacity, initial_temperature = 1.0)
        st, ions = plasma(mesh; pressure_reservoir = (bath, PROFILE), options...)
        step!(st, ions, h)
        final = dot(entering, st.fields.pe[WALLS[1]]) / sum(entering) / 0.5
        decay = (1 - z + z^2 / 2 - z^3 / 6 + z^4 / 24)^parts
        temperature = toroidal_annulus_diagnostics(st).pressure_bath.temperature[1]
        @test temperature ≈ final + (1 - final) * decay rtol = 1e-9
    end
    relax(1.0, 1)
    # Between walls that return the ions, the fields act in two half steps.
    relax(1.0, 2; particle_boundary = :specular)
    # The second stage of a much longer step would take more than the bath holds.
    @test_throws "negative or nonfinite trial energy" relax(32.0, 1)
end

@testset "Walls that return the ions change neither the fields nor the powers" begin
    # Between walls the model follows exact positions in space.
    free, walled = plasma(), plasma(; particle_boundary = :specular)
    (st, _), (other, _) = free, walled
    for (a, b) in zip(H._tah_field_arrays(st.fields), H._tah_field_arrays(other.fields))
        @test vec(a) ≈ vec(b) atol = 1e-13
    end
    for name in fieldnames(typeof(st.last_endpoint))
        a, b = getfield(st.last_endpoint, name), getfield(other.last_endpoint, name)
        @test [a...] ≈ [b...] atol = 1e-12
    end
    d, observed = toroidal_annulus_diagnostics(free...), toroidal_annulus_diagnostics(walled...)
    spin = getfield(observed, :mechanical_axial_angular_momentum)
    @test spin ≈ d.mechanical_axial_angular_momentum atol = 1e-12
    @test getfield(observed, :material).last_wall.count == (0, 0)
end

# The free step moves the ions together with the fields. Between walls the fields act for half a
# step, the ions fly, and the fields act again. This changes a step by the third order in its size.
@testset "A step between walls differs from a free step by its splitting alone" begin
    function distance(h)
        steps = map((:reject, :specular)) do particle_boundary
            st, ions = plasma(; particle_boundary)
            step!(st, ions, h)
            arrays = Any[st.beta..., st.fields.pe, ions[1].v..., ions[2].v...]
            return reduce(vcat, map(vec, arrays))
        end
        return norm(steps[1] - steps[2])
    end
    @test distance(1 / 256) / distance(1 / 512) ≈ 2^3 rtol = 0.1
end

# Most rates need no rational numbers. The exact frame, which test/meshes compares with the
# documented map, gives the expected values.
@testset "Position rates are rounded once in $T with $shape" for T in (Float32, Float64),
    shape in ((;), (; SHAPE..., triangularity = 0.25))

    mesh = ToroidalAnnulusGrid((3, 5, 3); R0 = 3, r_inner = 0.5, r_outer = 1, T, shape...)
    random = Xoshiro(1)
    for _ = 1:100
        point, v = Tuple(rand(random, T, 3) .* mesh.L), Tuple(randn(random, T, 3))
        geometry = H._tah_point_geometry(mesh, point)
        rates = H._tah_components(geometry.section.dual, Q.(geometry.trig[3:4]), Q.(v))
        @test H._tah_position_rate(mesh, point, v) == T.(rates)
    end
    @test_throws ArgumentError H._tah_position_rate(mesh, T.((0.6, 0, 0)), T.((1, 0, 0)))
end

@testset "Exact annulus observables on $T sections $shape" for T in (Float32, Float64),
    shape in ((;), (; SHAPE..., triangularity = 0.25))

    mesh = ToroidalAnnulusGrid((3, 5, 3); R0 = 3, r_inner = 0.5, r_outer = 1, T, shape...)
    rng = Xoshiro(53)
    p = ParticleSet{3,T}(11; m = 1.25, q = 1)
    for d = 1:3
        p.x[d] .= mesh.L[d] .* rand(rng, T, 11)
        p.v[d] .= randn(rng, T, 11)
    end
    p.weight .= rand(rng, T, 11)
    p.weight[1] = 0
    p.v[1][2], p.v[2][3] = floatmax(T), nextfloat(zero(T))
    # Evaluate the complete map, including the Cartesian radius before
    # rounding in a circular section and after rounding on a shaped grid.
    spin = zero(Q)
    for i in eachindex(p.weight)
        point = H._tah_point_geometry(mesh, ntuple(c -> p.x[c][i], 3))
        x, y, _ = H._tah_cartesian_point(mesh, point)
        spin += Q(p.m) * Q(p.weight[i]) * (x * Q(p.v[2][i]) - y * Q(p.v[1][i]))
    end
    @test H._tah_axial_momentum(mesh, [p], nothing) == spin

    f = (; n = rand(rng, T, mesh.n), B = ntuple(_ -> randn(rng, T, mesh.n), 3))
    f.B[2][1], f.B[3][end] = floatmax(T), nextfloat(zero(T))
    beta = ntuple(_ -> randn(rng, T, mesh.n), 3)
    metric = H._tah_metric(mesh)
    vol, deposited, magnetic, V, sections = H._tah_snapshot_integrals(mesh, f, beta, metric)
    expected = [H._tah_volume(mesh, I) for I in NODES]
    @test V == expected && vol == sum(expected)
    @test deposited == sum(expected .* Q.(f.n))
    @test magnetic == sum(sum(expected .* Q.(b) .^ 2) for b in f.B) / 2
    for (d, values) in enumerate(sections)
        total = fill(zero(Q), mesh.n[d])
        for I in NODES
            widths = (mesh.op.sbp.H[I[1]], mesh.dx[2], mesh.dx[3])
            total[I[d]] += Q(beta[d][I]) * prod(Q(widths[j]) for j = 1:3 if j != d)
        end
        @test values == total
    end
end
