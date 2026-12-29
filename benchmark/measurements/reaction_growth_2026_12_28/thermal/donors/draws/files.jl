include("../../startup.jl")
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
function fresh(T, policy, w)
    g = FourierGrid((2,), (one(T),))
    ps = [ParticleSet{1,T}(3; q = -1, m = 1), ParticleSet{1,T}(3; q = 1, m = 4)]
    for (k, p) in enumerate(ps)
        p.x[1] .= T(0.25)
        p.id .= UInt64.(3(k - 1) .+ (1:3))
        p.weight .= T[w, 1, 1]
    end
    ps[2].x[1][3] = T(0.75)
    ps[1].v[2][3] = one(T)
    # first particle pairs with first ion
    seed = first(i for i = 1:100 if begin
        r = Xoshiro(i)
        rand(r, T)
        rand(r, UInt64) < (UInt64(1) << 63)
    end)
    rec = (
        rate = T(128),
        policy = :unequal_weight,
        rng = Xoshiro(seed),
        neutral_transport = :ballistic,
    )
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = 0,
        cross_section = T(128),
        E_iz = 0,
        rng = Xoshiro(4096),
        recombination = rec,
        reuse_products = policy,
        residence_budget = (policy === :ballistic_residence ? 32 : nothing),
    )
    return init!(st, ps), ps
end
function replay_file(dest, file, record, archived)
    before = H._checkpoint_state(dest...)
    if archived
        save_run(file, record, capture_metadata(rng_seed = 4096))
    else
        serialize(file, record)
    end
    try
        archived ? load_archive!(dest..., file) : load_checkpoint!(dest..., file)
        @test isequal(H._checkpoint_state(dest...), record)
        return true
    catch e
        @test e isa ArgumentError
        @test isequal(H._checkpoint_state(dest...), before)
        @test !dest[1].busy[]
        println(sprint(showerror, e))
        return false
    end
end
function probe(T, policy, w, dir, report)
    run = fresh(T, policy, w)
    step!(run..., one(T))
    step!(run..., one(T))
    ck = H._checkpoint_state(run...)
    use = only(ck.product_uses)
    @assert use.product == 1
    tests = Any[(ck, true, :original)]
    if policy === :ballistic_residence
        @test use.sample.donor_draw isa T
        total = Q(256) * (Q(w) + 1)
        @test use.sample.time == Q(-log1p(-use.sample.clock_draw)) / total
        for key in (:clock_draw, :donor_draw)
            for x in (nextfloat(zero(T)), -zero(T), zero(T), T(2)^(-precision(T)))
                copy = deepcopy(ck)
                changed =
                    key == :clock_draw ? (clock_draw = x, time = Q(-log1p(-x)) / total) :
                    (donor_draw = x,)
                sample = merge(use.sample, changed)
                copy.product_uses[1] = merge(use, (sample = sample,))
                possible = !signbit(x) && denominator(Q(x)) <= 2^precision(T)
                push!(tests, (copy, possible, (key, x)))
            end
        end
    else
        bad = deepcopy(ck)
        bad.product_uses[1] = merge(use, (product = 2,))
        push!(tests, (bad, w < 2^precision(T), :rare_second))
    end
    for (state, possible, name) in tests, archived in (false, true)
        dest = fresh(T, policy, w)
        step!(dest..., one(T))
        file = joinpath(dir, "state")
        actual = replay_file(dest, file, state, archived)
        if actual
            @test isequal(H._checkpoint_state(dest...), state)
            step!(dest..., zero(T))
            @test isequal(H._checkpoint_state(dest...), state)
            resume = fresh(T, policy, w)
            save_checkpoint(file, dest...)
            load_checkpoint!(resume..., file)
            step!(dest..., T(1 / 16))
            step!(resume..., T(1 / 16))
            @test isequal(H._checkpoint_state(dest...), H._checkpoint_state(resume...))
        end
        push!(report, (; T, policy, w, name, archived, possible, actual))
        println(last(report))
        flush(stdout)
    end
end
report = Any[]
@testset "Physical donor support and file replay" begin
    mktempdir() do dir
        for T in (Float32, Float64), policy in (:ballistic_residence, true, :cell_local)
            for δ in (policy === :ballistic_residence ? (0,) : (0, 1))
                probe(T, policy, T(2^precision(T) - δ), dir, report)
            end
        end
    end
end
@show length(report) count(x -> x.actual != x.possible, report) Sys.maxrss()

@test length(report) == 68
@test only(ARGS) in ("before", "after")
@test count(x -> x.actual != x.possible, report) == (only(ARGS) == "before" ? 16 : 0)
