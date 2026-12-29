include("common.jl")
const snap = cuda_implicit_em_host_snapshot
function legacy_case(T, negative, direction, variable_dt)
    n = (3,)
    q = ParticleSet{1,T}(3; q = -1, m = 1)
    q.weight .= 1
    q.id .= (1, 2, 3)
    q.x[1] .= (0, 1, 2)
    q.v[2] .= T(direction / 8)
    p = ParticleSet{1,T}(1; q = 0, m = 1)
    p.weight[1] = 1
    p.id[1] = 4
    p.x[1][1] = T(1 / 4)
    for j = 1:3
        p.v[j][1] = negative ? -zero(T) : zero(T)
    end
    return init!(
        cuda_implicit_empic(
            n,
            T.(n),
            [to_gpu(q), to_gpu(p)];
            dt = T(1 / 8),
            background_charge = one(T),
            variable_dt,
        ),
    )
end
function replay(action, root, foreign = nothing)
    @assert action in ("write", "read")
    @assert (action == "write") == !ispath(root)
    mkpath(root)
    @testset "Historical neutral marker replay" for T in (Float32, Float64),
        negative in (false, true),
        direction in (-1, 1),
        variable_dt in (false, true)

        st = legacy_case(T, negative, direction, variable_dt)
        step!(st)
        saved = snap(st)
        @test saved.latest.iterations > 1
        name = joinpath(root, "$T-$negative-$direction-$variable_dt")
        raw, arc = name * ".raw", name * ".archive"
        if action == "write"
            save_checkpoint(raw, st)
            archive_run(arc, st; rng_seed = 5)
        end
        if !variable_dt
            @test_throws "requires its fixed interval" step!(st; dt = T(1 / 16))
            @test isequal(snap(st), saved)
        end
        dt = variable_dt ? T(1 / 16) : T(1 / 8)
        next = snap(step!(st; dt))
        if action == "write"
            serialize(name * ".next", next)
        else
            @test isequal(next, deserialize(name * ".next"))
            # Both environments publish their own package versions. Check
            # each explicitly, then compare every field of each state.
            other = joinpath(foreign, basename(name))
            localrelease = string(pkgversion(CUDA))
            otherrelease = Dict("6.4.1" => "6.6.0", "6.6.0" => "6.4.1")[localrelease]
            @test next.runtime.cuda == next.runtime.cufft == localrelease
            for (path, current) in ((other * ".raw", saved), (other * ".next", next))
                state = deserialize(path)
                @test isequal(
                    state,
                    (;
                        current...,
                        runtime = (; current.runtime..., cuda = otherrelease, cufft = otherrelease),
                    ),
                )
            end
            for (load, path) in
                ((load_checkpoint!, other * ".raw"), (load_archive!, other * ".archive"))
                @test load(st, path) === st
                @test isequal(saved, snap(st))
                @test isequal(next, snap(step!(st; dt)))
            end
        end
        for (load, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            @test load(st, path) === st
            @test isequal(saved, snap(st))
            @test isequal(next, snap(step!(st; dt)))
        end
        println(
            "CONTINUED ",
            (;
                T,
                negative,
                direction,
                variable_dt,
                action,
                opening = map(only, last(saved.opening.species).v),
                closing = map(only, last(saved.species).v),
            ),
        )
        flush(stdout)
    end
    @assert !MPI.Initialized()
end
replay(ARGS...)
