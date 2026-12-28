using HybridPlasmaPIC, Test, Serialization
const H = HybridPlasmaPIC
const writer = ARGS[1] == "write"
const out = joinpath(@__DIR__, "history90")
mkpath(out)
function build(kind, T = Float64)
    grid =
        kind == :spectral ? FourierGrid((5,), (T(5),)) :
        YeeGrid((5,), (T(5),); boundaries = (kind == :pec ? :pec : :periodic,))
    species = [ParticleSet{1,T}(5; q, m = 1) for q in (-1, 1)]
    for p in species
        p.weight .= 1
        p.x[1] .= 0.5:1:4.5
        p.v[2] .= p.q
        p.id .= 1:5
    end
    st = if kind == :spectral
        ImplicitEMPICStepper(grid, CIC(), species; c = 2, component_forcing = true, reduce_turns = true)
    else
        st = ImplicitYeeEMPICStepper(
            grid,
            species;
            c = 2,
            shape = YeeTriangularCloud(T(0.5)),
            kinematics = kind in (:proper, :scheduled) ? :relativistic : :nonrelativistic,
            subcycles = kind == :scheduled ? (2, 4) : nothing,
            particle_boundary = kind == :pec ? :reject : :periodic,
        )
    end
    init!(st, species)
end
function attempt(f)
    try
        f()
        return "accepted"
    catch e
        return sprint(showerror, e)
    end
end
function test_edits(kind)
    st = build(kind)
    step!(st, st.owners, 1 / 8)
    diag = kind == :spectral ? implicit_em_diagnostics : implicit_yee_em_diagnostics
    r = kind in (:proper, :scheduled) ? st.last_report.solve : st.last_report
    @assert !iszero(r.current_work)
    j = kind == :spectral ? st.fields.J : st.J
    for a in j
        fill!(a, 0)
    end
    check = attempt(() -> diag(st))
    zero = attempt(() -> step!(st, st.owners, 0))
    save = attempt(() -> save_checkpoint(joinpath(out, "bad-current"), st, st.owners))
    retry = attempt(() -> step!(st, st.owners, 1 / 8))
    println((; kind, current = Float64(r.current_work), check, zero, save, retry))
    flush(stdout)
end
function test_b_field()
    g = FourierGrid((5,), (2.5,))
    p = ParticleSet{1,Float64}[]
    st = ImplicitEMPICStepper(g, CIC(), p; c = 2)
    fill!(st.fields.B[3], 0.75)
    init!(st, p)
    step!(st, p, 0.125)
    fill!(st.fields.B[3], 0)
    r = st.last_report
    println((;
        scale = r.scales[3],
        constraint = r.constraint_scales[2],
        opening = -r.delta_field,
        check = attempt(() -> implicit_em_diagnostics(st)),
        zero = attempt(() -> step!(st, p, 0)),
    ))
    flush(stdout)
end
function save_or_check(kind, T)
    st = build(kind, T)
    path = joinpath(out, "$kind-$T")
    if writer
        step!(st, st.owners, 1 / 8)
        save_checkpoint(path, st, st.owners)
        archive_run(path * ".run", st, st.owners; rng_seed = 19)
        step!(st, st.owners, 1 / 16)
        save_checkpoint(path * ".next", st, st.owners)
    else
        for (f, file) in ((load_checkpoint!, path), (load_archive!, path * ".run"))
            f(st, st.owners, file)
            @test st.time[] == 3 / 8 - 1 / 4 && st.step[] == 1
            step!(st, st.owners, 1 / 16)
            expected = deserialize(path * ".next")
            got = H._checkpoint_state(st, st.owners)
            function identical(x, y)
                typeof(x) === typeof(y) || return false
                if x isa AbstractArray
                    return axes(x) == axes(y) && all(p -> identical(p...), zip(x, y))
                end
                if x isa Type ||
                   x isa Symbol ||
                   x isa Number ||
                   x isa AbstractString ||
                   x === nothing
                    return isequal(x, y)
                end
                all(i -> identical(getfield(x, i), getfield(y, i)), 1:fieldcount(typeof(x)))
            end
            @test identical(expected, got)
        end
    end
    println((; kind, T, writer))
    flush(stdout)
end
function time_retained(kind)
    st = build(kind)
    path = joinpath(out, "step-retained-$kind-$writer")
    times = zeros(5, 9)
    bytes = zeros(Int, 5, 9)
    for i = 1:9
        for p in st.owners
            p.v[2] .= p.q
        end
        foreach(a -> fill!(a, 0), (st.fields.E..., st.fields.B...))
        init!(st, st.owners)
        step!(st, st.owners, 1 / 8)
        ops = (
            @timed(implicit_yee_em_diagnostics(st)),
            @timed(step!(st, st.owners, 0)),
            @timed(save_checkpoint(path, st, st.owners)),
            @timed(load_checkpoint!(st, st.owners, path)),
            @timed(step!(st, st.owners, 1 / 16))
        )
        for j = 1:5
            times[j, i] = ops[j].time * 1e3
            bytes[j, i] = ops[j].bytes
        end
    end
    for (i, op) in enumerate((:diagnose, :zero, :save, :load, :step))
        println((;
            kind,
            op,
            ms = sort(times[i, 3:end])[4],
            bytes = sort(bytes[i, 3:end])[4],
            peak = Int(Sys.maxrss()),
        ))
    end
    flush(stdout)
end
println((; VERSION, path = pathof(H), threads = Threads.nthreads(), writer))
test_b_field()
for kind in (:spectral, :yee, :proper, :scheduled, :pec)
    test_edits(kind)
end
for kind in (:scheduled, :pec)
    time_retained(kind)
end
@testset "Fresh serial continuation" begin
    for kind in (:spectral, :yee, :proper, :scheduled, :pec), T in (Float32, Float64)
        save_or_check(kind, T)
    end
end
