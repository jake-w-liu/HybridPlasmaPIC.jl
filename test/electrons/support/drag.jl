# The drag between ions and electrons by the law of two bodies. The files that test the drag
# include this fixture.
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

"Return particles with the coordinates in the rows of `x` and the velocities in the rows of `v`."
function drifting(T, m, weight, x, v)
    ps = ParticleSet{size(x, 2),T}(length(weight); q = 1, m)
    foreach(copyto!, ps.x, eachcol(x))
    foreach(copyto!, ps.v, eachcol(v))
    copyto!(ps.weight, weight)
    return ps
end

"Return the same particles in arrays of another type."
function viewed(ps::ParticleSet{D,T}) where {D,T}
    arrays = map(a -> view(a, :), H._sce_particle_arrays(ps))
    return ParticleSet{D,T}(arrays[1:D], arrays[D+1:D+3], arrays[D+4:end]..., ps.q, ps.m)
end

# Two bodies approach their common velocity. The energy that they lose is heat.
function approach(ue, ui, me, mi, depth)
    common, kept = (me .* ue .+ mi .* ui) ./ (me + mi), exp(-big(depth))
    heat = me * mi / (me + mi) * sum(abs2, ue .- ui) * (1 - kept^2) / 2
    return common .+ kept .* (ue .- common), common .+ kept .* (ui .- common), heat
end

# The last population interacts once. The others do so for half of the time before it and after
# it. Return also the heat from each population and its first drift against the electrons.
function drag(ue, me, ui, mi, depths)
    n, ui, me, mi = length(ui), copy(ui), big(me), big.(mi)
    heat, first_drift = zeros(BigFloat, n), copy(ui)
    for (k, i) in enumerate([1:n; n-1:-1:1])
        k <= n && (first_drift[i] = ui[i] .- ue)
        depth = i == n ? depths[i] : depths[i] / 2
        ue, ui[i], gain = approach(ue, ui[i], me, mi[i], depth)
        heat[i] += gain
    end
    return ue, ui, heat, first_drift
end

"Return the exact momentum and kinetic energy of all particles."
function totals(species)
    mass = [Q(ps.m) * Q(w) for ps in species for w in ps.weight]
    v = ntuple(c -> [Q(u) for ps in species for u in ps.v[c]], 3)
    return map(u -> sum(mass .* u), v), sum(u -> sum(mass .* u .^ 2), v) / 2
end
