const MOQS = (-1 // 1, 2 // 3)
const QN = (-1, 1)
const GUIDE = [1 // 4, -1 // 8, 1 // 2]
const V0 = [1 // 8, 8 // 1, 1 // 4, 1 // 2, -4 // 1, -1 // 8]
const E0 = [1 // 4, 3 // 16, -3 // 8]
# Exact affine reconstruction from each species rotation per substep,
# followed by an independent three component Ampere solve.
function dense(h::Q, sub, old::Vector{Q})
    A = Q[0 GUIDE[3] -GUIDE[2]; -GUIDE[3] 0 GUIDE[1]; GUIDE[2] -GUIDE[1] 0]
    function carry(e)
        v = copy(old[1:6])
        j = zeros(Q, 3)
        x = zeros(Q, 6)
        for s = 1:2
            block = (3s-2):3s
            α = h * MOQS[s] / sub[s]
            for _ = 1:sub[s]
                particle_mid = (I - (α / 2) * A) \ (v[block] + (α / 2) * e)
                v[block] = 2particle_mid - v[block]
                j += QN[s] * particle_mid / sub[s]
                x[block] += h * particle_mid / sub[s]
            end
        end
        v, j, x
    end
    zero3 = zeros(Q, 3)
    j0 = carry(zero3)[2]
    dj = hcat((carry(e)[2] - j0 for e in eachcol(Matrix{Q}(I, 3, 3)))...)
    field_mid = (I + (h / 2) * dj) \ (old[7:9] - (h / 2) * j0)
    v, j, x = carry(field_mid)
    vcat(v, 2field_mid - old[7:9]), j, x
end
function dense_case(
    kind,
    n::NTuple{D,Int},
    sub;
    T = Float64,
    howmany = 3,
    h = 1 // 8,
    distributed = false,
    rank = 0,
    reduce = identity,
    grid = nothing,
    scale = 1 // 1,
    sum_all = identity,
) where {D}
    widths = T.((1 // 2, 1 // 4, 1 // 2)[1:D])
    lengths = n .* widths
    pts = collect(CartesianIndices(n))
    markers = rank == 0 ? length(pts) : 0
    ps = [ParticleSet{D,T}(markers; q, m) for (q, m) in ((-1, 1), (2, 3))]
    x0 = zeros(T, D, length(pts))
    for k in eachindex(vec(pts)), a = 1:D
        x0[a, k] = widths[a] * (pts[k][a] - 1 + 1 // 8)
    end
    for (s, p) in enumerate(ps)
        p.weight .= prod(widths) / s
        for k = 1:markers
            p.id[k] = k
            for a = 1:D
                p.x[a][k] = x0[a, k]
            end
            for a = 1:3
                p.v[a][k] = scale * V0[3s-3+a]
            end
        end
    end
    tol = T == Float64 ? 2e-11 : 5.0f-5
    opts = (c = 1.5, nonlinear_atol = tol, nonlinear_rtol = 0)
    spectral = kind == :spectral
    st = if distributed
        distributed_implicit_empic(grid, ps; opts..., component_forcing = true, reduce_turns = true)
    elseif spectral
        ImplicitEMPICStepper(
            FourierGrid(n, lengths),
            CIC(),
            ps;
            opts...,
            component_forcing = true,
            reduce_turns = true,
        )
    else
        g = YeeGrid(n, lengths; boundaries = ntuple(_ -> :periodic, D))
        ImplicitYeeEMPICStepper(
            g,
            ps;
            opts...,
            shape = YeeTriangularCloud(T(1 // 8)),
            subcycles = sub,
            preconditioner = :vacuum_maxwell,
        )
    end
    for a = 1:3
        fill!(parent(st.fields.E[a]), T(scale * E0[a]))
        fill!(parent(st.fields.B[a]), T(GUIDE[a]))
    end
    init!(st, ps)
    ref = scale .* Q.(vcat(V0, E0))
    shift = zeros(Q, 6)
    for t = 1:howmany
        ref, j, δ = dense(Q(h), sub, ref)
        shift += δ
        cost = @timed step!(st, st.owners, h)
        r = ledger(st)
        spectral ? implicit_em_diagnostics(st) : implicit_yee_em_diagnostics(st)
        fields = st.fields
        J = spectral ? fields.J : st.J
        err = 0.0
        for a = 1:3
            for (row, value) in ((fields.E[a], ref[a+6]), (fields.B[a], GUIDE[a]), (J[a], j[a]))
                err = max(err, maximum(abs, parent(row) .- Float64(value)))
            end
        end
        if spectral
            raw = maximum(maximum(abs, parent(fields.Jraw[a]) .- Float64(j[a])) for a = 1:3)
            charge = max(maximum(abs, parent(fields.rho_n)), maximum(abs, parent(fields.rho_np1)))
            raw = reduce(raw)
            charge = reduce(charge)
            @test raw < 100t * tol
            @test charge < 100t * tol
            rank == 0 && signal("raw and charge ", (; scale, t, raw, charge))
        end
        seen = zeros(Int, 2, length(pts))
        for (s, p) in enumerate(st.owners), k in eachindex(p.weight)
            seen[s, Int(p.id[k])] += 1
            for a = 1:3
                err = max(err, abs(p.v[a][k] - Float64(ref[3s-3+a])))
            end
            for a = 1:D
                err = max(
                    err,
                    wraperror(
                        p.x[a][k],
                        Float64(Q(x0[a, Int(p.id[k])]) + shift[3s-3+a]),
                        lengths[a],
                    ),
                )
            end
        end
        @test all(isone, sum_all(seen))
        err = reduce(err)
        if rank == 0 && t == 1
            signal(
                "rational midpoint ",
                (;
                    n,
                    T,
                    kind,
                    scale,
                    sub,
                    v = Float64.(ref[1:6]),
                    E = Float64.(ref[7:9]),
                    J = Float64.(j),
                    shift = Float64.(δ),
                ),
            )
        end
        rank == 0 && signal(
            "dense ",
            (
                kind,
                n,
                sub,
                T,
                t,
                distributed,
                err,
                Float64(r.energy_change),
                Float64(r.gauss),
                r.newton_iterations,
                r.linear_iterations,
                cost.bytes,
                cost.time,
            ),
        )
        @test err < 100t * tol
        @test abs(Float64(r.energy_change)) < 100tol * prod(lengths) * 64
    end
end
