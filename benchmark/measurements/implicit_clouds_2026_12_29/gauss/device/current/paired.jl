# Use two Julia processes with separate source roots and a fresh shared directory.
# Each takes an exclusive turn between marker files, alternating the first build.
function paired(kind, n, who, root)
    @assert who in ("before", "after")
    snap = kind == :ES ? cuda_implicit_electrostatic_host_snapshot : cuda_implicit_em_host_snapshot
    diag =
        kind == :ES ? cuda_implicit_electrostatic_host_diagnostics :
        cuda_implicit_em_host_diagnostics
    other = who == "before" ? "after" : "before"
    function sync(turn, mine)
        path = joinpath(root, string(kind, n, "_", turn, "_", mine ? who : other))
        if mine
            @assert !ispath(path)
            touch(path)
        else
            timedwait(() -> isfile(path), 1800; pollint = 0.015) == :ok || error("partner timeout")
        end
    end
    mktempdir() do dir
        path = joinpath(dir, "raw")
        st = build(kind, n)
        for _ = 1:4
            step!(st)
        end
        setup() = build(kind, n)
        advance() = step!(st)
        report() = diag(st)
        store() = save_checkpoint(path, st)
        restore() = load_checkpoint!(st, path)
        function block(label, f, count, pass)
            rows = [first(sample(f)) for _ = 1:count]
            if pass > 0
                println(kind, " ", n, " ", pass, " ", label, " ", rows)
            end
        end
        for pass = 0:13
            lead = isodd(pass) == (who == "before")
            if pass > 0
                if lead
                    sync(pass - 1, false)
                else
                    sync(pass, false)
                end
            end
            st = build(kind, n)
            for _ = 1:15
                step!(st)
            end
            block("setup", setup, 5, pass)
            block("step", advance, 5, pass)
            block("diag", report, 13, pass)
            block("save", store, 3, pass)
            state = snap(st)
            block("restore", restore, 3, pass)
            @assert isequal(snap(st), state)
            @assert state.step == 20
            phase = 2state.step * atan(1 / 16)
            E = kind == :ES ? state.fields.Ex : state.fields.E[2]
            v = only(state.species).v[kind == :ES ? 1 : 2]
            worst = max(
                maximum(abs, E .- sin(phase) / 8),
                maximum(abs, v .- cos(phase) / 8),
                maximum(abs, state.fields.rho),
            )
            println("error ", kind, " ", n, " ", pass, " ", worst)
            @assert worst < (kind == :ES ? 2e-10 : 1e-13)
            flush(stdout)
            sync(pass, true)
        end
        sync(13, false)
        println("peak RSS ", Sys.maxrss())
    end
end
for kind in (:ES, :EM), n in (257, 1025)
    paired(kind, n, ARGS...)
end
