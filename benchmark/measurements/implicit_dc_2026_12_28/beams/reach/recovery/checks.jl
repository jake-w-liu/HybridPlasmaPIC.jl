@testset "Nonlinear budget and rollback controls" begin
    cnt = [0, 0]
    for cap in (false, true),
        q in (-1, 1),
        nl = 1:5,
        ll in (2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 40)

        st0, ps, dt, t = open_wide(85)
        for p in ps
            p.q *= q
        end
        st = ImplicitEMPICStepper(
            st0.g,
            CIC(),
            ps;
            mobile = [false, true, true],
            c = 2,
            reduce_turns = true,
            component_forcing = cap,
            nonlinear_atol = 128eps(T),
            nonlinear_rtol = 0,
            max_linear = ll,
            max_newton = nl,
            max_jv_shrink = 0,
        )
        init!(st, ps)
        before = state(st, ps)
        a = replay!(st, ps, dt)
        w = st.work
        @test w.newton_iterations <= nl
        @test w.linear_iterations <= ll * min(nl, w.newton_iterations + 1)
        @test !st.busy
        if a === :ok
            cnt[1] += 1
            @test st.last_report.velocity_residual <= eps(T)
            @test st.last_report.delta_kinetic < 0 && st.last_report.particle_work < 0
            @test replay!(st, ps, t) in (
                :ok,
                :linear_residual,
                :nonlinear_limit,
                :unresolved_line_search,
                :backtrack_limit,
            )
        else
            cnt[2] += 1
            @test isempty(differences(before, state(st, ps)))
            @test step!(st, ps, zero(T)) === st
            @test isempty(differences(before, state(st, ps)))
        end
    end
    @show cnt
    @test all(>(0), cnt)
end
flush(stdout)

const history_rows = filter(
    s -> startswith(s, "Float"),
    readlines(joinpath(d0, "beams", "opening", "r383bscan.txt")),
)
function complete_history()
    good = zeros(Int, 3)
    @assert length(history_rows) == 496
    open(joinpath(outdir, "history_new.csv"), "w") do f
        for (i, line) in enumerate(history_rows)
            s = split(line, ",")
            U = s[1] == "Float64" ? Float64 : Float32
            st, ps, dt = varying(
                U,
                (3,),
                parse(Int, s[2]),
                1,
                parse(Int, s[5]),
                Symbol(s[4]),
                parse(Int, s[7]),
                parse(Bool, s[6]),
                parse(Int, s[3]),
            )
            h = ldexp(dt, -parse(Int, s[8]))
            for (j, τ) in enumerate((dt, h, h))
                a = replay!(st, ps, τ)
                @assert a == Symbol(s[8+j])
                println(f, join((i, j, a, stamp(st, ps)), ","))
                a === :ok || break
                good[j] += 1
            end
        end
    end
    @show good
end
@time complete_history()
