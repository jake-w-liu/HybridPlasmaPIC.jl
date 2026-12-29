using HybridPlasmaPIC, Random, Serialization, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
function impact(T, mode = :rest, n = 1; dist = false)
    g = FourierGrid((4,), (one(T),))
    ps = map([(-1, 1), (1, 4)]) do (q, m)
        v = ParticleSet{1,T}(n; q, m)
        v.id .= (q > 0 ? n : 0) .+ (1:n)
        v.x[1] .= collect(1:n) ./ (2n)
        v.v[1] .= mode == :rest ? T(1) : T(3)
        dist && (v.v[2] .= T.(1:n) ./ n)
        v.weight .= 1
        v
    end
    table = (; energy = (0, 1), cross_section = (2^20, 2^21), above_table = :hold)
    section = mode in (:rest, :stream) ? 2^20 : table
    drift = (1, 0, 0)
    target =
        mode === :rest ? (;) :
        mode === :moving ? (; neutral_velocity = drift) :
        (; neutral_streams = ((; fraction = 1, velocity = drift),))
    gas = (;
        neutral_inventory = n,
        cross_section = section,
        E_iz = 1 // 8,
        rng = Xoshiro(3),
        impact_recoil = (neutral_mass = 5, electron_fraction = 0.4),
        target...,
    )
    st = init!(IonizingElectrostaticPIC(g, ps; gas...), ps)
    step!(st, ps, T(1 / 16))
    @assert st.last.events == n
    step!(st, ps, T(1 / 16))
    @assert iszero(st.last.events)
    st, ps
end
function tamper(s)
    a = s.total_impact
    x = Q(1 // 64)
    [
        "available" => merge(a, (; available = a.available / 2)),
        "mode" => merge(
            a,
            (;
                electron_mode_rounding = a.electron_mode_rounding + x,
                ion_mode_rounding = a.ion_mode_rounding - x,
            ),
        ),
        "lab" => merge(
            a,
            (; ion_mode_rounding = a.ion_mode_rounding + x, lab_rounding = a.lab_rounding - x),
        ),
        "momentum" => merge(
            a,
            (; momentum_after = Base.setindex(a.momentum_after, a.momentum_after[1] - x, 1)),
        ),
    ]
end
function test_impact()
    for T in (Float32, Float64), mode in (:rest, :moving, :stream, :stream_table)
        orig = impact(T, mode)
        s = H._checkpoint_state(orig...)
        @assert s.total_impact.available == (mode === :rest ? 7 // 24 : 37 // 24)
        s0 = impact(T, mode)
        mktempdir() do dir
            raw = joinpath(dir, "receipt")
            faults = tamper(s)
            haskey(s, :bath_work) && push!(faults, "work" => s.total_impact)
            push!(faults, "primary" => s.total_impact)
            for (item, changed) in faults
                d = if item == "work"
                    merge(
                        s,
                        (;
                            total = merge(s.total, (; kinetic_loss = s.total.kinetic_loss - 1)),
                            bath_work = s.bath_work + 1,
                        ),
                    )
                elseif item == "primary"
                    merge(
                        s,
                        (;
                            total = merge(
                                s.total,
                                (; kinetic_loss = s.total.kinetic_loss - 1 // 64),
                            )
                        ),
                    )
                else
                    merge(s, (; total_impact = changed))
                end
                serialize(raw, d)
                try
                    load_checkpoint!(s0..., raw)
                    st = electrostatic_diagnostics(s0...).impact_recoil
                    @assert st.total.available == changed.available
                    @test ORIGINAL
                    println((;
                        T,
                        mode,
                        item,
                        status = :accepted,
                        original = s.total_impact.available,
                        restored = st.total.available,
                    ))
                catch err
                    err isa ArgumentError || rethrow()
                    @test !ORIGINAL
                    println((; T, mode, item, status = :refused, message = err.msg))
                end
            end
        end
    end
end
function cost(n)
    run = impact(Float64, :rest, n)
    state = H._checkpoint_state(run...)
    restore() = H._restore_checkpoint_state!(run..., state)
    validate() = H._validate_checkpoint_state(state, run[1])
    diag() = electrostatic_diagnostics(run...)
    mktempdir() do dir
        file = joinpath(dir, "run")
        ar = joinpath(dir, "archive")
        save_checkpoint(file, run...)
        archive_run(ar, run...; rng_seed = 1)
        for (label, f) in (
            (:validate, validate),
            (:restore, restore),
            (:diag, diag),
            (:save, () -> save_checkpoint(file, run...)),
            (:raw, () -> load_checkpoint!(run..., file)),
            (:archive, () -> load_archive!(run..., ar)),
            (:generate, () -> impact(Float64, :rest, n)),
        )
            f()
            GC.gc()
            reps = [(@timed f()) for i = 1:7]
            elapsed = sort!([rep.time for rep in reps])[4]
            bytes = sort!([rep.bytes for rep in reps])[4]
            println((; label, n, elapsed, bytes, rss = Sys.maxrss()))
        end
    end
end
test_impact()
cost(128)
