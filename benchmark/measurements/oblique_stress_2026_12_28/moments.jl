# Independent low-order local ion moments. Compare deposited charges and velocities with
# the production fields at each sampling time. Only the full-time, 4-d_i run uses this.
function moments(st, ps)
    h = st.op.dx[1]
    nx, ny = st.op.n
    volume = st.op.sbp.H .* h
    raw = zeros(nx, ny, 10)
    for i in eachindex(ps.weight)
        x, y = ps.x[1][i] / h, ps.x[2][i] / h
        a, b = min(nx - 2, floor(Int, x)), floor(Int, y)
        rx, ry = x - a, y - b
        u, v, w = ps.v[1][i], ps.v[2][i], ps.v[3][i]
        data = (1.0, u, v, w, u * u, u * v, u * w, v * v, v * w, w * w)
        for (j, wx) in ((a + 1, 1 - rx), (a + 2, rx)),
            (k, wy) in ((mod1(b + 1, ny), 1 - ry), (mod1(b + 2, ny), ry))

            c = wx * wy * ps.weight[i] / volume[j]
            for p in eachindex(data)
                raw[j, k, p] += c * data[p]
            end
        end
    end
    return raw
end
function recordmoments(io, st, ions)
    r = map(p -> moments(st, p), ions)
    q = r[1] .+ 2 * r[2]
    @test maximum(abs.(q[:, :, 1] .- st.fields.n)) < 1.e-11
    for j = 1:3
        @test maximum(abs.(q[:, :, j+1] .- st.fields.n .* st.fields.ui[j])) < 1.e-11
    end
    foreach(v -> write(io, v), r)
    flush(io)
end
