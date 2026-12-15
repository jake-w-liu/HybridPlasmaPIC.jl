# julia --startup-file=no --threads=1 --project=. benchmark/adaptive_dielectric_mode.jl
module AdaptiveDielectricMode
using HybridPlasmaPIC

# Unit charge and mass, unit square. A triangle of half-width one on a
# unit-period y axis sums to a constant. Its x profile spans the interface.
const A = 1 / 4
const VOLTAGE = 1 / 4
const INITIAL = (1.0, 4.0)
const FINAL = (2.0, 4.0)
const START = 7 / 16
const STOP = 1 / 8

profile(mesh, er) = [er[lo[1] < 1 // 2 ? 1 : 2] for lo in mesh.lower]

function seed(n, x)
    # Only the right material is split, producing hanging nodes at x = 1/2.
    split = [(0, (i, j)) for i = (n÷2+1):n for j = 1:2]
    mesh = CartesianAMRHierarchy((n, 2), (1.0, 1.0), split; periodic = (false, true))
    p = ParticleSet{2,Float64}(1)
    p.x[1][1], p.x[2][1], p.v[1][1] = x, 3 / 8, 1.0
    species = [p]
    st = AdaptiveCompositeElectrostaticPIC(
        mesh,
        species;
        clouds = (YeeTriangularCloud(A), YeeTriangularCloud(1.0)),
        electrode_gradient = (VOLTAGE, 0.0),
        permittivity = profile(mesh, INITIAL),
        rtol = 1e-12,
    )
    init!(st, species)
    return st, species
end

# Cumulative charge Q and its integral J from the second finite difference
# of truncated powers. Gauss gives D(s) = D(0) + Q(s-x). The voltage fixes D(0).
triangle(z, p) = max(z + A, 0.0)^p - 2 * max(z, 0.0)^p + max(z - A, 0.0)^p
Q(z) = triangle(z, 2) / (2A^2)
J(z) = triangle(z, 3) / (6A^2)

function displacement(x, er)
    @assert A <= x <= 1 - A
    left = J(0.5 - x)
    right = 1 - x - left
    return -(VOLTAGE + left / er[1] + right / er[2]) / (0.5 / er[1] + 0.5 / er[2])
end

# The nodal interpolant satisfies every weak row. The x derivative of
# each Q1 test is constant in x on each leaf, so only the mean E enters.
mean_field(l, r, x, d, er) = (d + (J(r - x) - J(l - x)) / (r - l)) / er

function centered_energy(er, hleft, hright)
    d = displacement(0.5, er)
    # Integrate (b + s²/(2A²))² on the active width A, and b² elsewhere
    # on this half. Subtract the integrated variance lost to cell averaging.
    half(b) = b^2 / 2 + b * A / 3 + A / 20
    loss(h) = h^2 / (36A) - h^4 / (180A^3)
    left = (half(d) - loss(hleft)) / er[1]
    right = (half(-1 - d) - loss(hright)) / er[2]
    return (left + right) / 2
end

function check_field(st, species, er, hr)
    b = composite_electrostatic_diagnostics(st, species)
    @assert b.inventory.particle == 1 && iszero(b.accounting_defect)
    @assert maximum(abs, b.weak_gauss_residual) <= b.solve_report.tolerance
    d = displacement(0.5, er)
    for k in eachindex(st.mesh.addresses)
        l, r = Float64(st.mesh.lower[k][1]), Float64(st.mesh.upper[k][1])
        expected = mean_field(l, r, 0.5, d, er[l < 0.5 ? 1 : 2])
        @assert abs(b.E_mean[1][k] - expected) < 1e-9
        @assert abs(b.E_mean[2][k]) < 1e-9
    end
    h = 1 / st.mesh.nbase[1]
    @assert abs(Float64(b.field_energy) - centered_energy(er, h, hr)) < 1e-10
    return b
end

function spatial(n)
    st, species = seed(n, 0.5)
    h = 1 / n
    before = check_field(st, species, INITIAL, h / 2)
    error = centered_energy(INITIAL, 0, 0) - Float64(before.field_energy)
    set_dielectric_permittivity!(st, species, profile(st.mesh, FINAL))
    after = check_field(st, species, FINAL, h / 2)
    work = after.material_transition
    # The right plate carries -D(1), independent of the Q1 mesh.
    plate = -VOLTAGE * (displacement(0.5, FINAL) - displacement(0.5, INITIAL))
    change = centered_energy(FINAL, h, h / 2) - centered_energy(INITIAL, h, h / 2)
    @assert abs(Float64(work.electrode_work) - plate) < 1e-10
    @assert abs(Float64(work.material_work) - (change - plate)) < 1e-10
    coarse = CartesianAMRHierarchy((n, 2), (1.0, 1.0); periodic = (false, true))
    regrid!(st, species, coarse)
    remapped = check_field(st, species, FINAL, h)
    mesh_work = centered_energy(FINAL, h, h) - centered_energy(FINAL, h, h / 2)
    @assert abs(Float64(remapped.mesh_work) - mesh_work) < 1e-10
    println((; n, error, plate, material = Float64(work.material_work), mesh_work))
    return error
end

# Independent semidiscrete acceleration on the 4-column base grid. Each
# strip contributes its constant Q1 field times the charge within it.
function acceleration(x)
    d = displacement(x, INITIAL)
    force = 0.0
    for (l, h, er) in ((0.0, 0.25, INITIAL[1]), (0.5, 0.125, INITIAL[2]))
        for a = l:h:(l+0.5-h)
            force += mean_field(a, a + h, x, d, er) * (Q(a + h - x) - Q(a - x))
        end
    end
    return force
end

function reference(steps)
    h = STOP / steps
    x, v = START, 1.0
    for _ = 1:steps
        a = acceleration(x)
        b = acceleration(x + h * v / 2)
        c = acceleration(x + h * (v + h * a / 2) / 2)
        d = acceleration(x + h * (v + h * b / 2))
        x += h * (v + h * (a + b + c) / 6)
        v += h * (a + 2b + 2c + d) / 6
    end
    return x, v
end

function temporal(steps, target)
    st, species = seed(4, START)
    for _ = 1:steps
        step!(st, species, STOP / steps)
    end
    p = only(species)
    x, v = p.x[1][1], p.v[1][1]
    @assert START < 0.5 < x && st.time == STOP
    b = composite_electrostatic_diagnostics(st, species)
    plate = -VOLTAGE * (displacement(x, INITIAL) - displacement(START, INITIAL))
    @assert abs(Float64(b.electrode.cumulative_work) - plate) < 1e-10
    @assert iszero(b.accounting_defect)
    error = hypot(x - target[1], v - target[2])
    println((; steps, x, v, error, plate))
    return error
end

function main()
    target = reference(2048)
    @assert maximum(abs, target .- reference(1024)) < 1e-10
    space = map(spatial, (4, 8, 16))
    time = map(n -> temporal(n, target), (4, 8, 16))
    for k = 2:3
        energy_order = log2(space[k-1] / space[k])
        orbit_order = log2(time[k-1] / time[k])
        println((; energy_order, orbit_order))
        # The coarsest charged layer has one cell across its half-width.
        @assert 1.7 < energy_order < 2.01
        @assert abs(orbit_order - 2) < 0.2
    end
end

main()
end
