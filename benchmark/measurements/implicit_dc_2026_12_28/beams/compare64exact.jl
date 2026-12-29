include("base.jl")
function compare64exact(tag)
    Q = BigFloat
    for row in filter(s -> startswith(s, "Float64,"), readlines(joinpath(@__DIR__, "scan0.txt")))
        st, ps, h = loadcase(row)
        label = replace(first(split(row, ",ok,")), "," => "/")
        for i = 2:3
            ref = independent(st, ps, h)
            result = advance(st, ps, h)
            if result != :ok
                println(join((tag, label, i, result), ","))
                break
            end
            w = st.work
            k = Q(st.g.kvec[1][2])
            P(x) = (circshift(Q.(x), 1) .- circshift(Q.(x), -1)) ./ (sqrt(Q(3)) * k)
            p0, p1 = P(w.old.rho_n), P(w.endpoint.rho_np1)
            jt = sum(Q, w.endpoint.Jraw[1]) / 3 .+ (p0 .- p1) ./ Q(h)
            et = sum(Q, w.z[19:21]) / 3 .+ p1
            E = st.fields.E[1]
            J = st.fields.J[1]
            v = vcat([Q.(p.v[1]) for p in ps]...)
            eq =
                Float64.((
                    maximum(abs, (J .- jt) ./ eps.(J)),
                    maximum(abs, (E .- et) ./ eps.(E)),
                    maximum(abs, v .- ref.v1) / eps(Float64),
                    (st.last_report.delta_kinetic - ref.DK) / ref.DK,
                    (st.last_report.particle_work - ref.DK) / ref.DK,
                    maximum(abs, E .- ref.E1) / maximum(abs, ref.E1),
                ))
            println(join((tag, label, i, result, eq...), ","))
        end
    end
end
setprecision(BigFloat, 256) do
    compare64exact(only(ARGS))
end
