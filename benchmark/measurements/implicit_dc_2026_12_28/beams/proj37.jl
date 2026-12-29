include("base.jl")
function stair(T, x, outward_hi)
    t = T(x)
    outward_hi && Q(t) > x && return prevfloat(t)
    !outward_hi && Q(t) < x && return nextfloat(t)
    return t
end
function check(st, ps, h)
    T = typeof(h)
    @assert advance(st, ps, h) == :unresolved_line_search
    w = st.work
    z = copy(w.z)
    H._implicit_em_residual!(w.trial_residual, st, z, true)
    idx = [1, 2, 3, 10, 11, 12]
    old = vcat(ps[2].v[1], ps[3].v[1])
    n = z[idx] .- w.trial_residual[idx] .* w.velocity_scale
    spacing = eps(w.velocity_scale)
    bound = Q(w.tolerance) * Q(w.electric_scale)
    options = map(eachindex(old)) do i
        a = T[n[i]]
        abs(n[i] - old[i]) > 2spacing || return a
        for v in (n[i] - spacing, n[i] + spacing, prevfloat(n[i]), nextfloat(n[i]))
            0 < abs(v - n[i]) <= spacing || continue
            any(t -> T((Q(old[i]) + Q(t)) / 2) == T((Q(old[i]) + Q(v)) / 2), a) || push!(a, v)
        end
        a
    end
    count = feas = done = 0
    for v in Iterators.product(options...)
        z[idx] .= v
        H._implicit_em_residual!(w.trial_residual, st, z)
        target = Q.(w.old.E[1]) .- Q(h) .* Q.(w.endpoint.J[1])
        lo = stair.(T, target .- bound, false)
        hi = stair.(T, target .+ bound, true)
        any(lo .> hi) && continue
        count += 1
        function project(raw)
            z[19:21] .= raw
            H._implicit_em_residual!(w.trial_residual, st, z)
            return copy(w.endpoint.E[1])
        end
        pl, ph = project(lo), project(hi)
        if any(pl .> hi) || any(ph .< lo)
            println(
                "disjoint ",
                Float64.((target .- Q.(ph)) ./ bound),
                " .. ",
                Float64.((target .- Q.(pl)) ./ bound),
            )
            continue
        end
        feas += 1
        function floats(l, r)
            a = T[l]
            while last(a) < r
                push!(a, nextfloat(last(a)))
                length(a) < 10000 || error("large range")
            end
            a
        end
        for raw in Iterators.product(floats.(lo, hi)...)
            p = project(raw)
            if all((lo .<= p) .& (p .<= hi))
                done += 1
                println("admissible ", (collect(v) .- n) ./ spacing, " ", raw, " ", p)
                break
            end
        end
    end
    @show count feas done
end
check(loadcase(failed[37])...)
