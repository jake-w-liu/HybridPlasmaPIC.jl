# P06/M020: a pulse meets three absorbing layers, their edges and their corner in 3D.
#
#   julia --project=. benchmark/yee_layer_characterization/corner3d.jl RESOLUTION OUTPUT
#
# The pulse starts at the lower corner of a cube. The conducting lower planes act as mirrors, so
# it radiates like a pulse in free space into every direction of the octant. Each upper face has
# a layer in front of its conducting wall. A larger vacuum gives the field without any return.
# The scattered energy is that of the difference in the inner cube in front of the layers.
#
# The limits were fixed before the first run. A ray along the unit vector n keeps the fraction
# exp(-4*rate*DEPTH/3*n[d]) of its energy when it returns from face d through a quadratic layer.
# To reach the inner cube again after face d alone it needs n[d]*t >= 2*LENGTH - INNER while its
# other coordinates n*t stay below INNER. Any other way back crosses more of the layers.
using HybridPlasmaPIC, Printf

const LENGTH, DEPTH, INNER = 4.0, 1.5, 2.5
const RATE = 4.0
const DURATION, RETURNED = 12.0, 9.0
const RADIUS = 1.5
const LIMIT = let far = 2 * LENGTH - INNER
    exp(-4 * RATE * DEPTH / 3 * far / hypot(far, INNER, INNER))
end

# E = curl of (0, 0, F) on the lattice has no divergence. F is even in x and y and odd in z, as
# the conducting planes require, and vanishes beyond RADIUS.
function potential(x, y, z)
    s = (x^2 + y^2 + z^2) / RADIUS^2
    return s < 1 ? z * (1 - s)^6 : 0.0
end

function vacuum(cells, dx)
    n, L = ntuple(_ -> cells, 3), ntuple(_ -> cells * dx, 3)
    grid = YeeGrid(n, L; boundaries = (:pec, :pec, :pec))
    model = MaxwellVacuum(grid; c = 1.0)
    E, h = model.fields.E, dx / 2
    for (c, value) in (
        (1, (x, y, z) -> (potential(x, y + h, z) - potential(x, y - h, z)) / dx),
        (2, (x, y, z) -> (potential(x - h, y, z) - potential(x + h, y, z)) / dx),
    )
        x, y, z = yee_coordinates(grid, :electric, c)
        reach = map(line -> 1:searchsortedlast(line, RADIUS + dx), (x, y, z))
        for I in CartesianIndices(reach)
            E[c][I] = value(x[I[1]], y[I[2]], z[I[3]])
        end
    end
    apply_yee_pec!(model.fields, grid)
    return model
end

function layered(method, axes, cells, dx, dt)
    model, depth = vacuum(cells, dx), round(Int, DEPTH / dx)
    upper(inside, outside) = ntuple(d -> (outside, d in axes ? inside : outside), 3)
    options = (; dt, cells = upper(depth, 0), peak_rate = upper(RATE, 0.0))
    method === :conductive &&
        return model, init!(YeeConductiveLayer(model; options..., face_accounting = true))
    peaks = (; kappa_peak = upper(2.0, 1.0), alpha_peak = upper(0.4, 0.0))
    stretch = method === :cpml ? peaks : (;)
    return model, init!(YeePML(model; options..., stretch...))
end

# The energy of the difference of two models in the inner cube.
function scattered_energy(model, reference, dx)
    total = 0.0
    for (family, name) in ((:electric, :E), (:magnetic, :B)), c = 1:3
        a, b = getproperty(model.fields, name)[c], getproperty(reference.fields, name)[c]
        inner = map(line -> 1:searchsortedlast(line, INNER), yee_coordinates(model.g, family, c))
        total += sum(I -> abs2(a[I] - b[I]), CartesianIndices(inner))
    end
    return dx^3 * total / 2
end

closed(owner::YeeConductiveLayer) = iszero(absorber_diagnostics(owner).bookkeeping_residual)
closed(owner::YeePML) = iszero(pml_diagnostics(owner).bookkeeping_residual)

function main(resolution, output)
    dx = 1 / resolution
    dt, cells = dx / 2, round(Int, LENGTH / dx)
    steps = round(Int, DURATION / dt)
    # A signal passes one cell in each step. It cannot come back from the walls of the reference.
    reach = steps + round(Int, (RADIUS + INNER) / dx) + 8
    reference, bare = vacuum(cld(reach, 2), dx), vacuum(cells, dx)
    everywhere = (1, 2, 3)
    names = [:conductive, :pml, :cpml, :open_x, :open_y, :open_z]
    settings = [
        (:conductive, everywhere),
        (:pml, everywhere),
        (:cpml, everywhere),
        (:cpml, (2, 3)),
        (:cpml, (1, 3)),
        (:cpml, (1, 2)),
    ]
    runs = [layered(method, axes, cells, dx, dt) for (method, axes) in settings]
    energy = em_field_energy(reference)
    println((; resolution, cells, reference = reference.g.n, steps, energy, LIMIT))
    rows = NamedTuple[]
    for step = 1:steps
        step_maxwell!(reference, dt)
        step_maxwell!(bare, dt)
        foreach(run -> step_maxwell!(last(run), dt), runs)
        iszero(rem(step, resolution ÷ 2)) || continue
        ratio(model) = scattered_energy(model, reference, dx) / energy
        scattered = zip(names, map(ratio ∘ first, runs))
        push!(rows, (; time = step * dt, bare = ratio(bare), scattered...))
        println(join((@sprintf("%s %.3e", key, value) for (key, value) in pairs(last(rows))), "  "))
        flush(stdout)
    end
    mkpath(output)
    open(joinpath(output, "corner3d-$resolution.csv"), "w") do io
        println(io, join(keys(first(rows)), ','))
        foreach(row -> println(io, join(values(row), ',')), rows)
    end
    failed = String[]
    gate(name, passed, value) = (println((; name, passed, value)); passed || push!(failed, name))
    peak(name, keep) = maximum(row -> row[name], filter(row -> keep(row.time), rows))
    early, late = <=(RETURNED), >(RETURNED)
    gate("bare walls return the pulse", peak(:bare, early) > 0.1, peak(:bare, early))
    for name in (:conductive, :pml, :cpml)
        value = peak(name, early)
        gate("$name layers absorb the pulse", value <= LIMIT, value)
        gate("$name layers stay quiet later", peak(name, late) <= value, peak(name, late))
    end
    for name in (:open_x, :open_y, :open_z)
        gate("$name shows the missing layer", peak(name, early) > 10 * LIMIT, peak(name, early))
    end
    gate("exact ledgers", all(run -> closed(last(run)), runs), length(runs))
    isempty(failed) || error("failed: " * join(failed, ", "))
    return nothing
end

main(parse(Int, ARGS[1]), ARGS[2])
