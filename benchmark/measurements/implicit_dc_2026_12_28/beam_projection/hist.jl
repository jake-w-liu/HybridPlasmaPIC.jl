module Hist
const d1 = dirname(@__DIR__)
include(joinpath(d1, "beams/base.jl"))
const mark = last(split(ARGS[end], ":"))
const outdir = mkpath(ENV["HPIC_BEAM_OUT"])
using SHA
verify = read(joinpath(d1, "beams/verify.jl"), String)
Base.include_string(
    @__MODULE__,
    "function setup(row)" *
    first(split(last(split(verify, "function setup(row)")), "function sweep")),
)
const histrows = filter(s -> startswith(s, "Float"), readlines(joinpath(d1, "beams/r360scan.txt")))
@assert length(histrows) == 496
function run()
    c = zeros(Int, 3)
    open(joinpath(outdir, "history" * mark * ".csv"), "w") do io
        for (i, row) in enumerate(histrows)
            st, ps, dt, h = setup(row)
            for (j, hh) in enumerate((dt, h, h))
                before = state(st, ps)
                status = advance(st, ps, hh)
                @assert !st.busy
                @assert string(status) == split(row, ",")[8+j] (i, j, status)
                if status != :ok
                    @assert isempty(differences(before, state(st, ps)))
                    @assert step!(st, ps, zero(hh)) === st
                    println(io, join((i, j, status), ","))
                    break
                end
                c[j] += 1
                r = implicit_em_diagnostics(st, ps).last_report
                @assert r.energy_change == sum(r.defects)
                @assert maximum((r.velocity_residual, r.electric_residual, r.magnetic_residual)) <=
                        r.tolerance
                @assert maximum((r.continuity, r.gauss, r.magnetic_divergence)) <=
                        256eps(typeof(hh))
                @assert r.linear_iterations <= r.newton_iterations * st.controls.max_linear
                @assert r.residual_evaluations ==
                        2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
                println(
                    io,
                    join(
                        (
                            i,
                            j,
                            status,
                            dt_digest(st, ps),
                            r.linear_iterations,
                            r.residual_evaluations,
                        ),
                        ",",
                    ),
                )
            end
        end
    end
    @show c
    flush(stdout)
end
@time run()
end
