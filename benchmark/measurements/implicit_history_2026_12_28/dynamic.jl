# Add to the independent random-position eigensystem and grid update.
function timed_ensemble(m)
    trials = 48
    free = Float64[]
    final = Float64[]
    worst = zeros(3)
    maxiters = 0
    t = 0.0
    bytes = 0
    for j = 1:trials
        st, s, _ = trial(m, 910000 + 100m + j)
        ref = reference(s)
        rho_free = weights(mod.(s.x + h * s.v, side))' * (s.q / m)
        push!(free, sum(abs2, rho_free))
        measurement = @timed step!(st, st.owners, h)
        t += measurement.time
        bytes += measurement.bytes
        f = field_error(st, ref)
        p = 0.0
        ids = zeros(Int, 2m)
        for (species, ps) in enumerate(st.owners), k in eachindex(ps.weight)
            idx = Int(ps.id[k])
            ids[idx] += 1
            @assert ps.tag[k] == 10 + species &&
                    ps.weight[k] == 1 / m &&
                    ((species - 1) * m < idx <= m * species)
            for d = 1:3
                p = max(p, abs(ps.x[d][k] - ref.x1[idx, d]), abs(ps.v[d][k] - ref.V[idx, d]))
                if distributed
                    @assert 1 + floor(Int, ps.x[d][k]) in
                            axes(PencilArrays.global_view(st.fields.rho_np1), d)
                end
            end
        end
        p = gmax(p)
        @test all(==(1), gsum(ids))
        r = implicit_em_diagnostics(st).last_report
        maxiters = max(r.newton_iterations, maxiters)
        @test max(r.electric_residual, r.magnetic_residual, r.velocity_residual) <= tol
        @test max(r.continuity, r.gauss, r.magnetic_divergence) <= 256eps()
        @test r.delta_kinetic + r.delta_field == sum(r.defects)
        w = maximum(
            abs,
            map(
                -,
                Float64.((
                    r.delta_kinetic,
                    r.delta_field,
                    r.particle_work,
                    r.raw_work,
                    r.current_work,
                )),
                ref.work,
            ),
        )
        @test max(f, p, w) <= 128tol
        worst .= max.(worst, (f, p, w))
        push!(final, gsum(sum(abs2, parent(st.fields.rho_np1))))
    end
    C = (2 / 3)^3
    A = (7 / 15)^3 - C^2
    B = 1 / (8N) - 1 / N^2
    expected = 2 * (C - 1 / N) / m
    stderr = sqrt((2m * A + 4m * (2m - 1) * B) / (m^4 * trials))
    z = (sum(free) / trials - expected) / stderr
    @test abs(z) <= 3.5
    observed = sqrt(sum(final) / trials)
    note((;
        m,
        free = sqrt(sum(free) / trials),
        observed,
        z,
        worst,
        maxiters,
        seconds = gmax(t),
        bytes = gmax(bytes),
    ))
    observed
end
@testset "Independent positions and velocities, measured after 144 coupled steps" begin
    note((;
        VERSION,
        source = pathof(HybridPlasmaPIC),
        threads = Threads.nthreads(),
        blas = BLAS.get_num_threads(),
        distributed,
    ))
    rms_final = map(timed_ensemble, (4, 16, 64))
    exponent_final = log(rms_final[1] / rms_final[3]) / log(16)
    @test 0.2 <= exponent_final <= 0.8
    note((; rms_final, exponent_final, peak = gmax(Sys.maxrss())))
end
