include("setup.jl")
include("reference.jl")
function evaluate(io, T, dim, shift, ref; kwargs...)
    s, ps = streaming(T, true, dim, shift, 5; kwargs...)
    actual = try
        step!(s, ps, T(6))
        :pass
    catch e
        e isa ImplicitEMConvergenceError || rethrow()
        e.reason
    end
    w = s.work
    println(
        io,
        (;
            T,
            dim,
            shift,
            kwargs,
            actual,
            updates = w.newton_iterations,
            iters = w.linear_iterations,
            probes = w.residual_evaluations,
            nlast = w.solver.iterations,
        ),
    )
    if actual == :pass
        r = s.last_report
        println(
            io,
            "   accepted ",
            (r.velocity_residual, r.electric_residual, r.magnetic_residual),
            " / ",
            r.tolerance,
            " work ",
            Float64(r.current_work),
        )
        return
    end
    @assert s.step[] == 0 && s.last_report === nothing && !s.busy
    if actual == :linear_residual
        A = H._ImplicitHybridJacobian(s)
        A.scale .= 1
        N = H._implicit_pic_right_preconditioner(s)
        vals(x) = [x[(dim+3c-1)*27+1+(i-1)*3^(dim-1)] for i = 1:3, c = 0:1]
        println(io, "   z=", vals(w.z), " residual=", vals(w.residual), " rhs norm=", norm(w.rhs))
        println(
            io,
            "   delta=",
            vals(w.solver.x),
            " defect=",
            vals(w.action),
            " ratio=",
            norm(w.action) / norm(w.rhs),
        )
        if dim == 1 && shift == 0
            v = copy(w.solver.x)
            target = similar(v)
            for i = 1:w.solver.iterations
                basis = mul!(similar(v), N, w.solver.V[i])
                az = mul!(similar(v), A, basis)
                am = mul!(similar(v), A, -basis)
                println(
                    io,
                    "   basis",
                    i,
                    "=",
                    vals(basis),
                    " | A*b=",
                    vals(az),
                    " | A*b+A*(-b)=",
                    vals(am + az),
                )
            end
            for i = 1:4
                defect = mul!(similar(v), A, v) - w.rhs
                defect[1:81] .= 0
                v .-= mul!(target, N, defect)
                new = mul!(similar(v), A, v) - w.rhs
                res = H._implicit_em_residual!(w.trial_residual, s, w.z + v)
                println(
                    io,
                    "   field refinement",
                    i,
                    " defect=",
                    vals(new),
                    " ratio=",
                    norm(new) / norm(w.rhs),
                    " nonlinear=",
                    res,
                )
            end
        end
    end
    test = exacttrial!(s, ps, ref, dim, shift)
    println(
        io,
        "  independent trial ",
        test,
        " tolerance=",
        w.tolerance,
        " /eps ",
        test ./ eps(T),
        " J ",
        extrema(w.endpoint.J[dim]),
    )
end
open(joinpath(@__DIR__, ARGS[1] * "-0.log"), "w") do io
    ref = reference()
    println(io, "reference ", map(x -> Float64.(x), ref))
    for T in (Float64, Float32), dim in (1, 2, 3), shift = 0:2
        evaluate(io, T, dim, shift, ref)
        if shift == 0
            evaluate(io, T, dim, shift, ref; component_forcing = true)
        end
        flush(io)
    end
end
