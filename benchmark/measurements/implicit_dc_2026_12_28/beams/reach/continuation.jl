# Real Fourier matrix and a periodic triangular profile. The reference
# continues from the high-precision first solution, before storing it.
function reference_step(position, velocity, field, q, m, weight, step)
    k = 2big(pi) / 3
    P = [2sin(k * (i - j)) / (3k) for i = 0:2, j = 0:2]
    D = [-2k * sin(k * (i - j)) / 3 for i = 0:2, j = 0:2]
    shape(x) = [max(0, 1 - abs(mod(y - j + big"1.5", 3) - big"1.5")) for j = 0:2, y in x]
    h = BigFloat(step)
    w = q .* weight
    guess = copy(velocity)
    for _ = 1:200
        v = (velocity + guess) / 2
        mid = shape(position .+ h / 2 .* v)
        x = mod.(position .+ h .* v, 3)
        ρ = shape(x) * w
        J = mid * (w .* v)
        E = P * ρ .+ (sum(field) - h * sum(J)) / 3
        em = (field + E) / 2
        u = velocity .+ h .* (q ./ m) .* (transpose(mid) * em)
        u[1:3] .= 0
        if maximum(abs, guess - u) < big"1e-62"
            K = dot(m .* weight, (u - velocity) .* (u + velocity)) / 2
            @assert abs(K - h * dot(J, em)) < big"1e-43"
            @assert maximum(abs, D * E - ρ) < big"1e-56"
            @assert abs(sum(E - field) + h * sum(J)) < big"1e-56"
            return (; x, u, E, K)
        end
        guess = u
    end
    error("Reference midpoint iteration did not converge")
end

function nearest_opening!(st, ps, h, ref)
    H._implicit_em_stage!(st, ps, h)
    H._implicit_em_ready_constraints!(st)
    w = st.work
    w.tolerance = st.controls.atol
    @assert iszero(st.controls.rtol) && w.electric_scale == 1 && all(iszero, w.old.E[1])
    H._implicit_pic_residual!(w.residual, st, w.z)
    A = H._ImplicitHybridJacobian(st)
    for j in eachindex(w.z)
        A.scale[j] = H._implicit_pic_scale(st, j, 18)
    end
    z = copy(w.z)
    z[[1, 2, 3, 10, 11, 12]] .= F.(ref.v1[4:9])
    H._implicit_pic_residual!(w.trial_residual, st, z)
    J = copy(w.endpoint.J[1])
    z[19:21] .= -h .* J
    m = H._implicit_pic_final_residual!(w.trial_residual, st, z)
    @assert J == w.endpoint.J[1]
    direct = copy(w.endpoint.E[1])
    kinetic, _, particle = H._implicit_em_work(st)
    good =
        maximum(m) <= w.tolerance &&
        m[1] <= eps(F) &&
        !H._implicit_em_missed_response(w, z, w.trial_residual)
    if good
        copyto!(w.endpoint.rho_n, w.old.rho_n)
        H._implicit_em_endpoint_gate(st, H._implicit_em_trial_defects!(st))
    end
    Δ = (z .- w.z) ./ A.scale
    @assert H._implicit_pic_shifted.(w.z, one(F), A.scale, Δ, true) == z
    limit = H._gmres_norm(A, w.residual) / 2
    standard = H._implicit_pic_linear_residual!(st, A, Δ, false) / limit
    resolving = H._implicit_pic_linear_residual!(st, A, Δ, true) / limit
    return (; direct, J, kinetic, particle, good, standard, resolving)
end

function continuations()
    rows = split.(readlines(joinpath(out, "openings.csv")), ',')
    open(joinpath(out, "continuations.csv"), "w") do io
        for row in rows
            row[2] == "ok" && parse(Float64, row[9]) > 2 || continue
            i = parse(Int, row[1])
            st, ps, h, _ = setup(i)
            r = independent(st, ps, h)
            initial = vcat([BigFloat.(p.x[1]) for p in ps]...)
            a = reference_step(initial, r.v0, BigFloat.(st.fields.E[1]), r.q, r.m, r.weight, h)
            @assert maximum(abs, a.u - r.v1) < big"1e-55"
            @assert maximum(abs, a.E - r.E1) < big"1e-52"
            @assert abs(a.K - r.DK) < big"1e-41"
            p = nearest_opening!(st, ps, h, r)
            X = -Q(h) .* Q.(p.J)
            τ = Q(st.controls.atol)
            joint = τ + τ * max(one(Q), maximum(abs, X) + τ)
            S = max(one(F), maximum(abs, p.direct))
            for j in (i, i + 2)
                @assert design[j][1:6] == design[i][1:6] && design[j][8] == design[i][8]
                t = ldexp(h, -design[j][7])
                second = reference_step(a.x, a.u, a.E, r.q, r.m, r.weight, t)
                onefield = map(x -> axial_limits(x, t, S, st.controls.atol), p.direct)
                allfields = map(x -> exact_limits(x, Q(t), joint), X)
                fixed = axial_error_floor(onefield, second.E)
                every = axial_error_floor(allfields, second.E)
                @assert every <= fixed
                println(
                    io,
                    join(
                        (
                            j,
                            p.good,
                            p.standard,
                            p.resolving,
                            Float64(p.kinetic),
                            Float64(p.particle),
                            Float64(a.K),
                            Float64(second.K),
                            Float64(fixed),
                            Float64(every),
                        ),
                        ",",
                    ),
                )
            end
        end
    end
end
