using MPI, PencilArrays, PencilFFTs
include("common.jl")
include(joinpath(pwd(), "test/support/pencil_fields.jl"))
const comm = MPI.COMM_WORLD
@assert MPI.Comm_size(comm) == 2
mmax(x) = MPI.Allreduce(x, max, comm)
for T in (Float32, Float64), layout in ((2, 1), (1, 2))
    n = (5, 5, 3)
    g = distributed_fourier_grid(n, T.(n); process_grid = layout)
    empty = ParticleSet{3,T}[]
    large, tiny = floatmax(T) / 4, nextfloat(zero(T))
    for scale in (0, 1)
        for mult in (6000, 3000, 32768, 1, 200000)
            a = mult * tiny
            f = I -> (a, -a, zero(T))[I[3]+1]
            st = distributed_implicit_empic(g, empty)
            fill_cells!(I -> (large, zero(T), -large)[I[3]+1] * scale, st.fields.E[3])
            fill_cells!(f, st.fields.E[1])
            err = try
                init!(st, empty)
                mmax(largest_error(f, st.fields.E[1])) / tiny
            catch e
                sprint(showerror, e)
            end
            RANK == 0 && println("TE ", (T, layout, scale, mult), " error/tiny ", err)
            flush(stdout)
        end
    end
    for W in (32, 128, 256)
        st, ps = build(T, W, 3, 0, n; grid = g, idx = RANK+1:2:prod(n))
        r = try
            step!(st, ps, T(6))
            implicit_em_diagnostics(st).last_report
        catch e
            e isa ImplicitEMConvergenceError || rethrow()
            e.reason
        end
        if r isa Symbol
            @assert st.step[] == 0 && st.time[] == 0 && !st.busy && st.last_report === nothing
            RANK == 0 && println("FAIL ", (T, layout, W), " ", r)
        else
            @assert max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <=
                    r.tolerance ==
                    128eps(T)
            @assert max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps(T)
            @assert r.energy_change == sum(r.defects) == r.delta_field + r.delta_kinetic
            @assert H._implicit_pic_counters_valid(
                r,
                st.controls,
                H._implicit_em_dimension(st.g, 0),
            )
            RANK == 0 && println(
                "PASS ",
                (T, layout, W),
                " ",
                (r.newton_iterations, r.linear_iterations, r.backtracks),
            )
        end
        flush(stdout)
    end
end
