function esprobe()
    n = 8
    function row(q, pattern)
        p = ParticleSet{1,Float64}(n; q, m = 1)
        p.x[1] .= 0:n-1
        p.weight .= [pattern(i) ? 0x1p65 : 0.0 for i = 1:n]
        return SC.resident(p)
    end
    for mode in (:background, :bias)
        stream = [
            row(1, mode === :background ? (i -> true) : isodd),
            row(-1, mode === :background ? (i -> true) : iseven),
        ]
        st = cuda_implicit_electrostatic_stepper(
            n,
            8.0,
            stream;
            dt = 1,
            background_charge = mode === :background ? 1 : 0,
            mean_electric = mode === :background ? 0 : 1,
        )
        try
            init!(st)
            state = cuda_implicit_electrostatic_host_snapshot(st)
            @show mode state.fields Ex_mean = (sum(Rational{BigInt}, state.fields.Ex) / n)
            if mode === :background
                step!(st)
                @show cuda_implicit_electrostatic_host_diagnostics(st)
                mktempdir() do dir
                    path = joinpath(dir, "replay")
                    save_checkpoint(path, st)
                    load_checkpoint!(st, path)
                    @show cuda_implicit_electrostatic_host_snapshot(st).fields
                end
            end
        catch ex
            ex isa ArgumentError || rethrow()
            @show mode ex
        end
        flush(stdout)
    end
end
esprobe()
