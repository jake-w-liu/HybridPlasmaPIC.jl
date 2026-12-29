# Reconstruct the candidate kick from accepted pre-kick electron-only
# control velocities. Use MPFR at 256 bits and reference mass-weighted
# group deviations from its barycentre. Retain failed site energy.
function validate_group(q, p, mesh, r, exposure)
    T = eltype(q.weight)
    vel = map(copy, q.v)
    expected = zeros(Q, mesh.n)
    sites = Dict{CartesianIndex{3},Vector{Int}}()
    for i in eachindex(q.weight)
        0 < q.x[1][i] < mesh.L[1] && q.weight[i] > 0 || continue
        j = ntuple(3) do d
            a = Q(q.x[d][i]) / Q(mesh.dx[d])
            m = floor(Int, a)
            mod(m + (a - m > 1 // 2), mesh.n[d]) + 1
        end
        push!(get!(Vector{Int}, sites, CartesianIndex(j)), i)
    end
    released = zero(Q)
    accepted = skipped = 0
    for I in CartesianIndices(expected)
        dose = exposure * r.gain_one_node_power[I[1], I[2]]
        iszero(dose) && continue
        members = get(sites, I, Int[])
        expected[I] = dose
        length(members) >= 2 || continue
        masses = Q(q.m) .* Q.(q.weight[members])
        vc = [Q(q.v[d][i]) for i in members, d = 1:3]
        mean = sum(vc .* masses, dims = 1) ./ sum(masses)
        dev = vc .- mean
        heat = sum(dev .^ 2 .* masses) / 2
        @assert heat > 0
        trial = setprecision(BigFloat, 256) do
            scale = sqrt(BigFloat(1 + dose / heat))
            T.(BigFloat.(mean) .+ BigFloat.(dev) .* scale)
        end
        dk = sum((Q.(trial) .^ 2 .- vc .^ 2) .* masses) / 2
        if dk > 0
            accepted += 1
            released += dose
            expected[I] = zero(Q)
            for d = 1:3
                vel[d][members] = trial[:, d]
            end
        else
            skipped += 1
        end
    end
    @test expected == r.pending_energy
    @test same(vel, p.v)
    @test released == r.last_work.ideal
    @test (iszero(released) && iszero(r.last_work.stored)) ||
          (released > 0 && r.last_work.stored > 0)
    println((;
        T,
        r.population,
        accepted,
        skipped,
        actual = Float64(r.last_work.stored),
        ideal = Float64(released),
        pending = Float64(sum(expected)),
    ))
end
