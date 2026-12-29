# All 496 historical inputs, plus restart, precision and signed work controls.
include("../recovery/cases.jl")
include("../continuation.jl")
const lines = filter(
    line -> startswith(line, "Float"),
    readlines(joinpath(d0, "beams", "opening", "r383bscan.txt")),
)

function history(line, U)
    _, p, k, kind, shift, force, first, exponent = split(line, ',')
    st, ps, h = varying(
        U,
        (3,),
        parse(Int, p),
        1,
        parse(Int, shift),
        Symbol(kind),
        parse(Int, first),
        parse(Bool, force),
        parse(Int, k),
    )
    t = ldexp(h, -parse(Int, exponent))
    return st, ps, (h, t, t)
end

function rerun(line, U)
    st, ps, steps = history(line, U)
    records = String[]
    for h in steps
        code = replay!(st, ps, h)
        push!(records, String(code))
        code == :ok || break
    end
    return records
end

function restart(line, U)
    fresh() = history(line, U)
    st, ps, steps = fresh()
    @test replay!(st, ps, steps[1]) == :ok
    mktempdir() do folder
        for j = 2:3
            file = joinpath(folder, "step$j")
            archive = joinpath(folder, "archive$j")
            save_checkpoint(file, st, ps)
            archive_run(archive, st, ps; rng_seed = 250)
            old = state(st, ps)
            result = replay!(st, ps, steps[j])
            next = state(st, ps)
            for (load, path) in ((load_checkpoint!, file), (load_archive!, archive))
                other, particles, _ = fresh()
                load(other, particles, path)
                @test isempty(differences(old, state(other, particles)))
                @test step!(other, particles, zero(U)) === other
                @test replay!(other, particles, steps[j]) === result
                @test isempty(differences(next, state(other, particles)))
                if result !== :ok
                    @test isempty(differences(old, state(other, particles)))
                    @test replay!(other, particles, steps[j] / 16) === :ok
                end
            end
            result == :ok || break
        end
    end
end

function signs(i)
    st, ps, steps = history(lines[i], Float32)
    x = vcat([BigFloat.(p.x[1]) for p in ps]...)
    v = vcat([BigFloat.(p.v[1]) for p in ps]...)
    e = BigFloat.(st.fields.E[1])
    for (j, h) in enumerate(steps)
        r = independent(st, ps, h)
        ref = reference_step(x, v, e, r.q, r.m, r.weight, h)
        local_total = r.DK + (sum(abs2, r.E1) - sum(abs2, BigFloat.(st.fields.E[1]))) / 2
        total = ref.K + (sum(abs2, ref.E) - sum(abs2, e)) / 2
        @test replay!(st, ps, h) == :ok
        q = st.last_report
        obs = cmpref(r, st, ps)
        println((;
            i,
            j,
            obs,
            total = Float64(total),
            actual = Float64(q.energy_change),
            ideal = Float64(ref.K),
            local_total = Float64(local_total),
        ))
        if j >= 2
            @test sign(q.delta_kinetic) == sign(q.particle_work) == sign(ref.K) == sign(r.DK)
            @test sign(q.energy_change) == sign(total) == sign(local_total)
            @test obs[6] == obs[7] == 0
            @test obs[4] <= 2
            @test abs(q.delta_kinetic - q.particle_work) <= abs(q.particle_work) / 8
        end
        x, v, e = ref.x, ref.u, ref.E
    end
end

@testset "Archived histories, unequal-step rollback, retry and restart" begin
    @test length(lines) == 496
    complete = zeros(Int, 3)
    wider = zeros(Int, 3)
    gains = Int[]
    for (i, line) in enumerate(lines)
        U = startswith(line, "Float32") ? Float32 : Float64
        current = rerun(line, U)
        complete[1:length(current)] .+= current .== "ok"
        if occursin(",unresolved_line_search,", line)
            restart(line, U)
            repeat64 = rerun(line, Float64)
            wider[1:length(repeat64)] .+= repeat64 .== "ok"
            if all(==("ok"), current) && length(current) == 3
                push!(gains, i)
                signs(i)
            else
                @test current == ["ok", "unresolved_line_search"]
            end
        else
            @test current == ["ok", "ok", "ok"]
        end
    end
    @show complete gains wider
    @test complete == [496, 444, 444]
    @test gains == [374, 384]
end
