@assert ARGS[2] == "proposal"
include("axial.jl")
function assessnear()
    for line in readlines(joinpath(rootdir, "diffproposal.tsv"))
        tokens = split(line)
        key = design()[parse(Int, tokens[1])]
        st, ps, dt, d = buildwider(key)
        step!(st, ps, dt)
        ref = independent(st, ps, d)
        step!(st, ps, d)
        v1 = vcat([BigFloat.(p.v[1]) for p in ps]...)
        nearest = BigFloat.(Float32.(ref.v1))
        m = ref.m .* ref.weight
        qk = sum(m .* (nearest .^ 2 .- ref.v0 .^ 2)) / 2
        r = st.last_report
        act = BigFloat(r.delta_kinetic)
        raw = (qk - ref.DK) / ref.DK
        changed = (act - qk) / ref.DK
        residual = (act - ref.DK) / ref.DK
        println(
            join((tokens[1], (Float64.((raw, changed, residual)))..., count(v1 .!= nearest)), ","),
        )
    end
end
setprecision(assessnear, BigFloat, 256)
