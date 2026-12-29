include("base.jl")
function probe(st, ps, h, key)
    T = typeof(st.c)
    @assert advance(st, ps, h) == :unresolved_line_search
    w = st.work
    z = copy(w.z)
    opening = w.old.E[1]
    r0 = H._implicit_em_residual!(w.trial_residual, st, z, true)
    E0 = copy(w.endpoint.E[1])
    J0 = copy(w.endpoint.J[1])
    bound = Q(w.tolerance) * Q(w.electric_scale)
    L = map(eachindex(E0)) do i
        d = gcd(Q(eps(E0[i])), Q(h) * Q(eps(J0[i])))
        a = Q(opening[i]) / d
        Float64(abs(a - round(a)) * d / bound)
    end
    target = Q.(opening) .- Q.(J0) .* Q(h)
    fixed = Float64.(abs.(target .- Q.(T.(target))) ./ bound)
    z[19:21] .= fma.(-h, J0, opening)
    r = H._implicit_em_residual!(w.trial_residual, st, z, true)
    actual = Float64.(abs.(target .- Q.(w.endpoint.E[1])) ./ bound)
    idx = [1, 2, 3, 10, 11, 12]
    op = vcat(ps[2].v[1], ps[3].v[1])
    println(
        key,
        " n=",
        w.newton_iterations,
        " l=",
        w.linear_iterations,
        " v/e=",
        r0[1] / eps(T),
        " fixed=",
        round.(fixed; digits = 2),
        " proj=",
        round.(actual; digits = 2),
        " lattice=",
        round.(L; digits = 2),
    )
    println(
        "    E0=",
        opening,
        " E1=",
        E0,
        " J=",
        J0,
        " step/eps=",
        round.((w.z[idx] .- op) ./ eps(T); digits = 1),
    )
    maximum(L) > 1 && return
    normal = z[idx] .- w.trial_residual[idx] .* w.velocity_scale
    spacing = eps(w.velocity_scale)
    @assert all(abs.(w.trial_residual[idx]) .<= eps(T))
    dirs = map(eachindex(idx)) do k
        opts = T[normal[k]]
        if abs(normal[k] - op[k]) > 2spacing
            for x in (
                normal[k] + spacing,
                normal[k] - spacing,
                nextfloat(normal[k]),
                prevfloat(normal[k]),
            )
                abs(x - normal[k]) <= spacing || continue
                any(y -> H._implicit_em_mean(op[k], y) == H._implicit_em_mean(op[k], x), opts) || push!(opts, x)
            end
        end
        opts
    end
    shifts = Vector{Float64}[]
    m = cnt = ready = 0
    for vec in Iterators.product(dirs...)
        m += 1
        z[idx] .= vec
        H._implicit_em_residual!(w.trial_residual, st, z)
        blocked = H._implicit_em_axial_blocked(st, true)
        blocked && continue
        cnt += 1
        z[19:21] .= fma.(-h, w.endpoint.J[1], opening)
        m1 = H._implicit_em_residual!(w.trial_residual, st, z, true)
        maximum(m1) <= w.tolerance || continue
        m1[1] <= eps(T) || continue
        ready += 1
        push!(shifts, Float64.((z[idx] .- normal) ./ spacing))
    end
    unique!(shifts)
    sort!(shifts, by = d -> (count(!iszero, d), sum(abs, d)))
    println(
        "    active ",
        map(length, dirs),
        " total ",
        m,
        " current ",
        cnt,
        " good ",
        ready,
        " moves ",
        first(shifts, 3),
    )
    flush(stdout)
end
for (i, row) in enumerate(
    filter(
        s -> startswith(s, "Float") && occursin(",unresolved_line_search,", s),
        readlines(joinpath(@__DIR__, "r360scan.txt")),
    ),
)
    @time probe(loadcase(row)..., "$i " * row[1:findfirst(",ok,", row).start-1])
end
