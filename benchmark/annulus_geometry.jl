# julia --startup-file=no --threads=1 --project=. benchmark/annulus_geometry.jl
# The manufactured electric field has nonzero tangential traces. Apply the
# annulus operators before the equipotential controller clamps those traces.
module AnnulusGeometry
using HybridPlasmaPIC
using LinearAlgebra

const H = HybridPlasmaPIC
const INNER, OUTER = 0.5, 1.0
const R0, Z0 = 3.0, 0.5
const SHAPES = (
    (1.0, 0.0, 0.0, 0.0),
    (1.5, 0.0, 0.0, 0.0),
    (1.5, 0.25, 0.125, 0.0),
    (1.5, 0.25, 0.125, -0.25),
    (1.5, 0.25, 0.125, 0.25),
)

function embedding(shape, r, u, v)
    k, a, b, d = shape
    s = sin(2π * u)
    R = R0 + r * (a + cos(2π * u) + d * s^2)
    return [R * cos(2π * v), R * sin(2π * v), Z0 + r * (b + k * s)]
end

# The cross section has area πκr². Its mean major radius uses the mean
# squared vertical coordinate of a unit disc, 1/4.
function enclosed(shape, r)
    k, a, _, d = shape
    return 2π^2 * k * r^2 * (R0 + r * (a + d / 4))
end

function geometry(mesh, shape, I)
    i, j, l = Tuple(I)
    nr, nu, nv = mesh.n
    q = (INNER + (OUTER - INNER) * (i - 1) / (nr - 1), (j - 1) / nu, (l - 1) / nv)
    x = embedding(shape, q...)
    # Differentiate the Cartesian embedding by complex steps. No real
    # subtraction is needed and the O(step²) bias is below Float64 roundoff.
    step = eps(Float64)
    A = zeros(3, 3)
    for c = 1:3
        shifted = Base.setindex(q, q[c] + step * im, c)
        A[:, c] = imag.(embedding(shape, shifted...)) ./ step
    end
    scale, J = H._tah_metric(mesh, I)
    basis = H._tah_basis(mesh, I)
    primal = H._tah_primal(mesh, basis, scale)
    dual = H._tah_reciprocal(mesh, basis, scale)
    P = [Float64(primal[c][r]) for r = 1:3, c = 1:3]
    D = [Float64(dual[c][r]) for r = 1:3, c = 1:3]
    tol = 128eps(eltype(mesh.r))
    @assert J > 0 && isapprox(Float64(J), -det(A); rtol = tol)
    @assert isapprox(P, A; rtol = tol)
    @assert isapprox(D, inv(A)'; rtol = tol)
    if i == 2 && j == 3 && l == 4
        logical = (q[1] - INNER, q[2], q[3])
        @assert isapprox(collect(to_cartesian(mesh, logical)), x; rtol = tol)
        @assert isapprox(collect(to_logical(mesh, Tuple(x))), collect(logical); rtol = tol)
    end
    if i == 1 || i == nr
        area = Float64.(collect(H._tah_area_vector(mesh, I)))
        @assert isapprox(area, cross(A[:, 3], A[:, 2]) / (nu * nv); rtol = tol)
    end
    return (; x, P, D, J, dual, scale, volume = Float64(H._tah_volume(mesh, I, J)))
end

row(field, I) = [Float64(a[I]) for a in field]

function measure(::Type{T}, shape, cells) where {T}
    k, a, b, d = shape
    # The pullbacks of E and B have poloidal degrees at most five and
    # toroidal degrees at most two. Only the radial mesh needs refinement.
    mesh = ToroidalAnnulusGrid(
        (cells + 1, 13, 5);
        R0,
        Z0,
        r_inner = INNER,
        r_outer = OUTER,
        elongation = k,
        radial_shift = a,
        vertical_shift = b,
        triangularity = d,
        T,
    )
    vector() = ntuple(_ -> zeros(T, mesh.n), 3)
    U, Ecov, Bcov, constant = vector(), vector(), vector(), vector()
    pressure = zeros(T, mesh.n)
    geometry_rows = map(I -> geometry(mesh, shape, I), CartesianIndices(mesh.n))
    face_pressure, face_power = zeros(2), zeros(2)
    for I in CartesianIndices(pressure)
        g = geometry_rows[I]
        x, y, z = g.x
        B, E = [-y, x, 1], [0, x * (1 + z), 1]
        pressure[I] = 1 + z
        velocity = map(H._exact_rational, Tuple(g.x))
        flux = H._tah_volume_flux(T, g.dual, g.J, velocity)
        physical = map(H._exact_rational, Tuple(B))
        components = map(direction -> H._tah_dot(direction, physical), g.dual)
        magnetic = H._tah_metric_apply(mesh, I, g.scale, components)
        @assert isapprox(Float64.(collect(magnetic)), g.P' * B; rtol = 128eps(T))
        for c = 1:3
            U[c][I] = flux[c]
            Ecov[c][I] = dot(g.P[:, c], E)
            Bcov[c][I] = H._from_exact(T, magnetic[c])
            constant[c][I] = dot(g.P[:, c], [1, -1, 2])
        end
        if I[1] == 1 || I[1] == cells + 1
            face = I[1] == 1 ? 1 : 2
            area = Float64.(collect(H._tah_area_vector(mesh, I)))
            outward = face == 1 ? -area : area
            face_pressure[face] += (1 + z) * dot(g.x, outward)
            face_power[face] += dot(cross(E, B), outward)
        end
    end
    op = mesh.op
    gradient = mixed_gradient!(vector(), pressure, op)
    divergence = mixed_divergence!(similar(pressure), U, op)
    current = mixed_curl!(vector(), Bcov, op)
    foreach(a -> (a .*= -1), current) # left-handed logical coordinates
    rate = mixed_curl!(vector(), Ecov, op)
    uniform = mixed_curl!(vector(), constant, op)
    budget = mixed_magnetic_rate_budget(Bcov, Ecov, current, rate, op)
    pressure_work = magnetic_work = current_work = 0.0
    face_error = center_error = uniform_error = 0.0
    for I in CartesianIndices(pressure)
        g = geometry_rows[I]
        x, y, z = g.x
        to_physical = g.P / Float64(g.J)
        grad = g.D * row(gradient, I)
        j, db = to_physical * row(current, I), to_physical * row(rate, I)
        uniform_error = max(uniform_error, norm(to_physical * row(uniform, I)))
        @assert norm(grad - [0, 0, 1]) <= 512eps(T)
        div = Float64(divergence[I]) / Float64(g.J)
        pressure_work += g.volume * (pressure[I] * div + dot(grad, g.x))
        magnetic_work += g.volume * dot([-y, x, 1], db)
        current_work += g.volume * dot([0, x * (1 + z), 1], j)
        err = norm(db - [x, 0, -1 - z])
        if I[1] == 1 || I[1] == cells + 1
            face_error = max(face_error, err)
        else
            @assert norm(j - [0, 0, 2]) <= 2048eps(T)
            if I[1] == cells ÷ 2 + 1
                center_error = max(center_error, err)
            end
        end
    end
    # The radial trapezoid integrates a quadratic volume density. Its
    # signed bias follows by integrating the r² term on each cell.
    h = (OUTER - INNER) / cells
    bias = π^2 * k * (a + d / 4) * (OUTER - INNER) * h^2
    exact = enclosed(shape, OUTER) - enclosed(shape, INNER)
    volume = sum(sum(g -> g.volume, slab) for slab in eachslice(geometry_rows; dims = 1))
    @assert abs(volume - exact - bias) <= 32eps(T) * exact
    for (face, r) in enumerate((INNER, OUTER))
        signed_volume = (face == 1 ? -1 : 1) * enclosed(shape, r)
        height = Z0 + b * r
        @assert isapprox(face_pressure[face], (3 + 4height) * signed_volume; rtol = 128eps(T))
        @assert isapprox(face_power[face], (height - 1) * signed_volume; rtol = 128eps(T))
    end
    tol = 512eps(T) * exact
    @assert uniform_error <= 1024eps(T)
    @assert abs(pressure_work - sum(face_pressure)) <= tol
    @assert abs(magnetic_work + current_work + sum(face_power)) <= tol
    @assert abs(magnetic_work - Float64(budget.magnetic_power)) <= tol
    @assert abs(current_work - Float64(budget.current_work)) <= tol
    @assert abs(sum(face_power) + Float64(budget.outward_poynting)) <= tol
    return (; center_error, face_error, uniform_error, volume, bias, face_pressure, face_power)
end

function main()
    for T in (Float32, Float64), shape in SHAPES
        previous = nothing
        for cells in (4, 8, 16)
            result = measure(T, shape, cells)
            println((; julia = VERSION, T, shape, cells, result))
            if previous !== nothing
                interior = log2(previous.center_error / result.center_error)
                boundary = log2(previous.face_error / result.face_error)
                println((; interior, boundary))
                @assert abs(interior - 2) < 0.25 && abs(boundary - 1) < 0.25
            end
            previous = result
        end
    end
end

main()
end
