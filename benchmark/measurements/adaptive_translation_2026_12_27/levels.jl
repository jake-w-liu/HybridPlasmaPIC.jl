include("stamp.jl")

# Refine eight neighbours of a periodic corner. Refine the child at that
# corner again. One remaining coarse cell is split after the macro step.
const n = (3, 2, 2)
const width = (1 // 2, 3 // 2, 5 // 4)
const movement = (1, 1, -1)
const dt = 1 / 4096
function box(offset; remesh = false)
    shift(level, index) = mod1.(index .+ offset .* 2^level, n .* 2^level)
    refs = [(0, shift(0, (i, j, k))) for i in (1, 3) for j = 1:2 for k = 1:2]
    remesh && push!(refs, (0, shift(0, (2, 1, 1))))
    push!(refs, (1, shift(1, (1, 1, 1))))
    return CartesianAMRHierarchy(n, Float64.(width .* n), Tuple(refs); periodic = true)
end

function ids(src, dst, shift)
    key(e, delta) = (e.axis, mod.(e.lower .+ delta, width .* n), e.upper .- e.lower)
    index = Dict(key(e, (0, 0, 0)) => i for (i, e) in enumerate(dst))
    p = [index[key(e, shift)] for e in src]
    @assert sort(p) == eachindex(dst)
    return p
end

function check(left, right, shift)
    x, y = left._field.topology, right._field.topology
    pe = ids(x.edges, y.edges, shift)
    pb = ids(x.faces, y.faces, shift)
    a, b = adaptive_maxwell_diagnostics(left), adaptive_maxwell_diagnostics(right)
    @assert a.electric == b.electric[pe] && a.magnetic == b.magnetic[pb]
    @assert a.time == b.time && a.step == b.step && a.finest_step == b.finest_step
    @assert a.splitting_work == b.splitting_work && a.rounding_work == b.rounding_work
    @assert get(a, :mesh_work, 0) == get(b, :mesh_work, 0)
    for d in (a, b)
        @assert d.electric_energy + d.magnetic_energy ==
                d.initial_energy + d.splitting_work + d.rounding_work + get(d, :mesh_work, 0)
    end
    println((;
        leaves = length(x.addresses),
        a.time,
        a.step,
        a.finest_step,
        mesh_work = Float64(get(a, :mesh_work, 0)),
        split = Float64(a.splitting_work),
        roundoff = Float64(a.rounding_work),
        rss_B = Int(Sys.maxrss()),
    ))
    flush(stdout)
end

function build(t, e, partitions)
    permittivity = [1 + level for (level, _) in t.addresses]
    field = AdaptiveMaxwellMultirate(t; dt, partitions, permittivity)
    return init!(field, e, adaptive_yee_curl(t, e))
end

function exercise(offset)
    origin = (0, 0, 0)
    shift = width .* offset
    x, y = AdaptiveYeeTopology(box(origin)), AdaptiveYeeTopology(box(offset))
    e = [mod(5i, 29) / 32 - 1 / 2 for i in eachindex(x.edges)]
    f = similar(e)
    f[ids(x.edges, y.edges, shift)] = e
    left, right = build(x, e, nothing), build(y, f, 3)
    check(left, right, shift)
    step!(left)
    advance_maxwell_subcycles!(right, 2)
    advance_maxwell_subcycles!(right, 2)
    @assert adaptive_maxwell_diagnostics(right).finest_step == 4
    check(left, right, shift)
    regrid!(left, box(origin; remesh = true))
    regrid!(right, box(offset; remesh = true))
    check(left, right, shift)
    step!(left)
    step!(right)
    check(left, right, shift)
end

stamp("three levels")
for offset in (movement, map(-, movement))
    r = @timed exercise(offset)
    println((; offset, seconds = r.time, bytes = r.bytes, compile = r.compile_time))
end
