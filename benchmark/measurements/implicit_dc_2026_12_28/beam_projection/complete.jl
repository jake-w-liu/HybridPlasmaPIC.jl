include("wide.jl")
const patched = readlines(joinpath(rootdir, "early.tsv"))
function allcases()
    @show VERSION pathof(H) Base.active_project() Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
    n = 0
    open(joinpath(rootdir, "fullreference.csv"), "w") do io
        for (i, key) in enumerate(keys1)
            split(patched[i])[3] == "ok" || continue
            st, ps, dt, h = buildwider(key)
            step!(st, ps, dt)
            ref = independent(st, ps, h)
            step!(st, ps, h)
            r = st.last_report
            @assert Float64(r.delta_kinetic) == parse(Float64, split(patched[i])[6])
            @assert Float64(r.particle_work) == parse(Float64, split(patched[i])[7])
            z = vcat([BigFloat.(p.v[1]) for p in ps]...)
            rounded = BigFloat.(T.(ref.v1))
            dv = ref.v1 .- ref.v0
            actual = z .- ref.v0
            wrong = count(dv .* actual .< 0)
            miss = count((abs.(dv) .> 2eps(T)) .& (actual .== 0))
            dkround = dot(ref.weight .* ref.m, rounded .^ 2 .- ref.v0 .^ 2) / 2
            roundeq = z == rounded
            vel = maximum(abs, z .- ref.v1) / eps(T)
            q = Q
            J = Q.(st.fields.J[1])
            Jraw = Q.(st.fields.Jraw[1])
            E0 = Q.(st.work.old.E[1])
            E1 = Q.(st.fields.E[1])
            mid = Q.(st.work.midpoint.E[1])
            @assert Q(h) * dot(mid, J) == r.current_work
            @assert Q(h) * dot(mid, Jraw) == r.raw_work
            @assert (sum(abs2, E1) - sum(abs2, E0)) / 2 == r.delta_field
            @assert r.energy_change == sum(r.defects) == r.delta_kinetic + r.delta_field
            @assert max(r.gauss, r.magnetic_divergence, r.continuity) <= 256eps(T)
            @assert r.linear_iterations <= r.newton_iterations * st.controls.max_linear
            @assert r.residual_evaluations ==
                    2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
            ev = (r.delta_kinetic - ref.DK) / ref.DK
            ew = (r.particle_work - ref.Wp) / ref.Wp
            ed = (dkround - ref.DK) / ref.DK
            eE = maximum(abs, BigFloat.(st.fields.E[1]) .- ref.E1) / maximum(abs, ref.E1)
            println(
                io,
                join(
                    (
                        i,
                        i in gains,
                        wrong,
                        miss,
                        roundeq,
                        r.velocity_residual / eps(T),
                        Float64.((
                            ref.DK,
                            r.delta_kinetic,
                            r.particle_work,
                            dkround,
                            ev,
                            ew,
                            ed,
                            eE,
                            vel,
                        ))...,
                    ),
                    ",",
                ),
            )
            n += 1
            n % 500 == 0 && flush(io)
        end
    end
    @show n
end
@time allcases()
