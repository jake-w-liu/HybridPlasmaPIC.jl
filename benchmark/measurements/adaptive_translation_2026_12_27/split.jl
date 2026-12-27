include("stamp.jl")
const Q = Rational{BigInt}

# Two base cells in each direction represent a periodically repeated slab.
# Compare the unit box explicitly at n = 4 before using this reduction.
function stationary(n, k; count = 2, single = false, sourced = false, uniform = false)
    lengths = ntuple(_ -> count / n, 3)
    cells = ntuple(_ -> uniform ? 2count : count, 3)
    refs = uniform ? () : Tuple((0, Tuple(i)) for i in CartesianIndices(cells) if isodd(i[1]))
    mesh = CartesianAMRHierarchy(cells, lengths, refs; periodic = true)
    t = AdaptiveYeeTopology(mesh)
    dt = 1 / (k * n)
    partitions = sourced ? 2 : nothing
    m = single ? AdaptiveMaxwellVacuum(t) : AdaptiveMaxwellMultirate(t; dt, sourced, partitions)
    e = zeros(length(t.edges))
    b = Float64[f.axis == 3 ? prod((f.upper.-f.lower)[1:2]) : 0 for f in t.faces]
    init!(m, e, b)
    field = single ? m : m._field
    function error()
        d = adaptive_maxwell_diagnostics(m)
        if !single
            @assert d.electric_energy + d.magnetic_energy ==
                    d.initial_energy + d.splitting_work + d.rounding_work
        end
        de = Q.(field.electric)
        db = Q.(field.magnetic) - Q.(b)
        he = H._ayh_apply(field._hodge.electric, de)
        hb = H._ayh_apply(field._hodge.magnetic, db)
        err = (sum(de .* he) + sum(db .* hb)) / Q(prod(lengths))
        return sqrt(Float64(err))
    end
    steps = round(Int, (1 / 32) / dt)
    @assert steps * dt == 1 / 32
    step_maxwell!(m, dt)
    initial = error()
    for _ = 2:steps
        step_maxwell!(m, dt)
    end
    @assert field.time == 1 / 32
    final = error()
    println((; n, k, count, steps, single, sourced, uniform, initial, final))
    flush(stdout)
    return (; initial, final)
end

stamp("stationary")
a = stationary(4, 32)
@assert stationary(4, 32; count = 4) == a
@assert stationary(4, 32; sourced = true) == a
@assert all(iszero, stationary(4, 32; single = true))
@assert all(iszero, stationary(4, 32; uniform = true))
errors = [a.final, stationary(4, 64).final, stationary(4, 128).final, stationary(4, 256).final]
ratios = errors[1:3] ./ errors[2:4]
println((; ratios))
@assert all(x -> 3.9 < x < 4.1, ratios)
for n in (2, 8, 16, 32, 64)
    @assert stationary(n, 32).initial == a.initial
end
