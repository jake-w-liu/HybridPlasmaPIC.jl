include(joinpath(@__DIR__, "..", "setup.jl"))
@assert NR == 2 && BLAS.get_num_threads() == 1 && FFTW.get_num_threads() == 1
if RANK == 0
    @show VERSION pathof(H) MPI.MPI_LIBRARY_VERSION_STRING
end
function trial(factor, shift, layout, policy)
    n = factor == 1 ? (3, 3, 3) : factor == 2 ? (7, 7, 3) : (5, 5, 3)
    multiple = factor == 2 ? 2 : 1
    power = factor == 2 ? 13 : 12
    T = Float32
    model, ps = streaming(
        T,
        false,
        3,
        shift,
        power;
        n,
        layout,
        component_forcing = policy,
        max_jv_shrink = 0,
    )
    if factor == 2
        for row in ps
            row.weight[row.weight.==1] .= 2
        end
        init!(model, ps)
    end
    err = try
        step!(model, ps, T(6multiple))
        nothing
    catch e
        e isa ImplicitEMConvergenceError || rethrow()
        e.reason
    end
    if err !== nothing
        @assert model.step[] == 0 && !model.busy
        return (; n, shift, layout, policy, err)
    end
    r = implicit_em_diagnostics(model).last_report
    @assert max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <=
            r.tolerance ==
            128eps(T)
    @assert max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps(T)
    @assert r.energy_change == sum(r.defects)
    row = model.owners[1]
    u0 = map(i -> mod1(CartesianIndices(n)[i][3] + shift, 3) == 3 ? -1 : 1, row.id)
    dv = (row.v[3] .- u0) ./ eps(T)
    rnge = (MPI.Allreduce(minimum(dv), min, COMM), MPI.Allreduce(maximum(dv), max, COMM))
    e = parent(model.fields.E[3])
    field = (MPI.Allreduce(minimum(e), min, COMM), MPI.Allreduce(maximum(e), max, COMM))
    wrong = MPI.Allreduce(count(>=(0), dv), +, COMM)
    return (;
        n,
        shift,
        layout,
        policy,
        err,
        rnge,
        field,
        wrong,
        velocity = r.velocity_residual / eps(T),
        E = r.electric_residual / eps(T),
        B = r.magnetic_residual / eps(T),
        linear = r.linear_iterations,
    )
end
for factor in (1, 3, 2),
    shift in (factor == 2 ? (1,) : 0:2),
    layout in ((1, 2), (2, 1)),
    policy in (false, true)

    v = trial(factor, shift, layout, policy)
    @test v.err === nothing
    @test v.wrong == 0 && last(v.rnge) < 0
    @test last(v.field) < 0
    RANK == 0 && println(v)
    flush(stdout)
end
MPI.Barrier(COMM)
