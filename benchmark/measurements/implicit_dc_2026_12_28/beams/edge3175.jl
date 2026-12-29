include("base.jl")
function amply()
    T = Float32
    st, ps, dt = varying(T, (3,), 13, 0.5, 0, :splitbias, 12, false, 15)
    step!(st, ps, dt)
    h = ldexp(dt, -6)
    ref = independent(st, ps, h)
    step!(st, ps, h)
    w = st.work
    z = copy(w.z)
    idx = [1, 2, 3, 10, 11, 12]
    vn = z[idx] .- w.velocity_scale .* w.residual[idx]
    v0 = T.(ref.v0[4:9])
    m = Q.(ref.m[4:9])
    weight = Q.(ref.weight[4:9])
    spacing = eps(w.velocity_scale)
    opts = map(eachindex(vn)) do i
        t = vn[i]
        if abs(t - v0[i]) > 2spacing
            unique(T[t, prevfloat(t), nextfloat(t), t-spacing, t+spacing])
        else
            T[t]
        end
    end
    @show ref.DK Float64(st.last_report.delta_kinetic) Float64(st.last_report.particle_work) vn v0 z[idx] map(
        length,
        opts,
    )
    accepted, least, shift, same, sameleast, sameshift = 0, 1.0, [], 0, 1.0, []
    results = Dict{Tuple{Vararg{Float32}},Bool}()
    equivalent = T.(w.midpoint_species[2].v[1])
    append!(equivalent, T.(w.midpoint_species[3].v[1]))
    observedE = copy(w.endpoint.E[1])
    for trial in Iterators.product(opts...)
        z[idx] .= trial
        H._implicit_em_residual!(w.trial_residual, st, z)
        H._implicit_em_axial_blocked(st, true) && continue
        z[19:21] .= fma.(-h, w.endpoint.J[1], w.old.E[1])
        m1 = H._implicit_em_residual!(w.trial_residual, st, z, true)
        maximum(m1) <= w.tolerance && m1[1] <= eps(T) || continue
        H._implicit_em_missed_response(w, z, w.trial_residual) && continue
        accepted += 1
        DK = dot(weight .* m, Q.(z[idx]) .^ 2 .- Q.(v0) .^ 2) / 2
        err = Float64(abs(DK - ref.DK) / abs(ref.DK))
        if err < least
            least = err
            shift = (z[idx] .- vn) ./ spacing
        end
        if equivalent == vcat(w.midpoint_species[2].v[1], w.midpoint_species[3].v[1]) &&
           observedE == w.endpoint.E[1]
            same += 1
            if err < sameleast
                sameleast = err
                sameshift = (z[idx] .- vn) ./ spacing
            end
        end
    end
    @show accepted least shift same sameleast sameshift
end
amply()
