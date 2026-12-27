# A change in the periodic origin must leave local fields and trajectories alone.
using HybridPlasmaPIC, Test, Main.TestSupport
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("../support/adaptive_yee.jl")

const N = (3, 2, 2)
const WIDTH = (1 // 2, 3 // 2, 5 // 4)
const LENGTHS = Q.(N .* WIDTH)

# Identify a tile or an edge by its positive orientation, starting corner and size.
function translated_ids(old, new, shift)
    key(e, delta) = (e.axis, mod.(e.lower .+ delta, LENGTHS), e.upper .- e.lower)
    lookup = Dict(key(e, (0, 0, 0)) => i for (i, e) in enumerate(new))
    ids = [lookup[key(e, shift)] for e in old]
    @test sort(ids) == eachindex(new)
    return ids
end

function translated_path(coupling, x, y, e, b)
    path = AdaptiveYeeTrajectory(x, y, 1)
    j = adaptive_yee_deposit_current(coupling, [path])
    electric = adaptive_yee_gather_electric(coupling, e, path)
    magnetic = adaptive_yee_gather_magnetic(coupling, b, path)
    # Work and nodal continuity are independent of the choice of translation.
    @test sum(electric .* (y .- x)) == sum(e .* j.impulse)
    out = zero(j.charge_before)
    for (edge, impulse) in zip(coupling.topology.edges, j.impulse)
        tail, head = edge.vertices
        out[tail] += impulse
        out[head] -= impulse
    end
    @test out == j.charge_before - j.charge_after
    if x[1] == y[1]
        # Positive-side cells own a path along a leaf face, at both a seam
        # and the translated interior plane. This also sets its ion density.
        mesh = coupling.mesh
        totals = H._AycTotals(length(mesh.addresses))
        H._ayc_deposit_current(coupling, [path], nothing, totals)
        residence = H._ayc_totals(totals)
        @test sum(residence) == 1
        @test all(i -> iszero(residence[i]) || mesh.lower[i][1] == x[1], eachindex(residence))
    end
    return (; j, electric, magnetic)
end

function evolved(topology, e)
    dt = 1 / 4096
    b = adaptive_yee_curl(topology, e)
    model = init!(AdaptiveMaxwellMultirate(topology; dt), e, b)
    d = adaptive_maxwell_diagnostics(step!(model))
    @test d.electric_energy + d.magnetic_energy ==
          d.initial_energy + d.splitting_work + d.rounding_work
    return model, d
end

function check_translation(left, right, shift)
    old, new = left.topology, right.topology
    nodes = Dict(point => i for (i, point) in enumerate(new.vertices))
    v = [nodes[mod.(x .+ shift, LENGTHS)] for x in old.vertices]
    p = translated_ids(old.edges, new.edges, shift)
    q = translated_ids(old.faces, new.faces, shift)
    e = [mod(7i, 19) - 9 for i in eachindex(p)]
    b = [mod(5i, 13) - 6 for i in eachindex(q)]
    f, g = similar(e), similar(b)
    f[p], g[q] = e, b
    # A fan diagonal, a coarse/fine crossing, and a path in a plane which is
    # a seam in one of the two boxes. Keep the full unwrapped displacement.
    for (a, z) in (
        ((1 // 8, 1 // 8, 1 // 8), (3 // 8, 3 // 8, 3 // 8)),
        ((1 // 3, 3 // 5, 1 // 7), (5 // 4, 4 // 7, 2 // 3)),
        ((0, 1 // 5, 1 // 7), (0, 3 // 4, 2 // 5)),
    )
        x, y = WIDTH .* a, WIDTH .* z
        u = mod.(x .+ shift, LENGTHS)
        l = translated_path(left, x, y, e, b)
        r = translated_path(right, u, u .+ (y .- x), f, g)
        @test l.j.charge_before == r.j.charge_before[v]
        @test l.j.charge_after == r.j.charge_after[v]
        @test l.j.impulse == r.j.impulse[p]
        @test l.electric == r.electric
        @test l.magnetic == r.magnetic
    end
    m, a = evolved(old, e)
    n, z = evolved(new, f)
    @test a.electric == z.electric[p]
    @test a.magnetic == z.magnetic[q]
    @test a.splitting_work == z.splitting_work && a.rounding_work == z.rounding_work
    if !isempty(left.mesh.refinements)
        base = CartesianAMRHierarchy(N, Float64.(LENGTHS); periodic = true)
        t = AdaptiveYeeTopology(base)
        a = adaptive_maxwell_diagnostics(regrid!(m, base))
        z = adaptive_maxwell_diagnostics(regrid!(n, base))
        @test a.electric == z.electric[translated_ids(t.edges, t.edges, shift)]
        @test a.magnetic == z.magnetic[translated_ids(t.faces, t.faces, shift)]
        @test a.mesh_work == z.mesh_work
        @test a.electric_energy + a.magnetic_energy ==
              a.initial_energy + a.splitting_work + a.rounding_work + a.mesh_work
    end
end

@testset "A periodic shift carries the refined leaf, particles and fields together" begin
    make(refs) =
        AdaptiveYeeCoupling(CartesianAMRHierarchy(N, Float64.(LENGTHS), refs; periodic = true))
    uniform = make(())
    check_translation(uniform, uniform, WIDTH)
    left, right = make(((0, (1, 1, 1)),)), make(((0, N),))
    check_translation(left, right, map(-, WIDTH))
    check_translation(right, left, WIDTH)
end
