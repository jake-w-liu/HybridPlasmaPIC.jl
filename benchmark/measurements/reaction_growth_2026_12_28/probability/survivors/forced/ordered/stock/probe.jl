using HybridPlasmaPIC, LinearAlgebra, Statistics, FFTW, Serialization, Random, Test
const H = HybridPlasmaPIC
include(joinpath(pwd(), "benchmark/source_restart.jl"))
FFTW.set_num_threads(1)
@assert VERSION == v"1.13.5" && startswith(pathof(H), pwd())
@assert Threads.nthreads() == 1 == BLAS.get_num_threads() == FFTW.get_num_threads()
@show VERSION pathof(H) Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
const after = !isempty(ARGS) && ARGS[1] == "after"
function oracle(rows, required, n, b)
    for mask = 0:(1<<n)-1
        count_ones(mask) == b && mask & required == required || continue
        good = true
        i = mask
        for k = 1:b
            p = trailing_zeros(i) + 1
            if !rows(p, k)
                good = false
                break
            end
            i &= i - 1
        end
        good && return true
    end
    return false
end
function match_check()
    cases = 0
    for n = 0:4, b = 0:n
        for mask = 0:(1<<n)-1
            required = BitVector(!iszero(mask & (1 << (p - 1))) for p = 1:n)
            for bits = 0:(1<<(n*b))-1
                f = (p, k) -> !iszero(bits & (1 << ((p - 1) * b + k - 1)))
                @assert H._ionizing_es_ordered_births(f, required, b) == oracle(f, mask, n, b)
                cases += 1
            end
        end
    end
    rng = Xoshiro(206)
    for t = 1:5000
        n = rand(rng, 5:14)
        b = rand(rng, 0:n)
        mask = rand(rng, 0:(1<<n)-1)
        required = BitVector(!iszero(mask & (1 << (p - 1))) for p = 1:n)
        compat = rand(rng, Bool, n, b)
        f = (p, k) -> compat[p, k]
        @assert H._ionizing_es_ordered_births(f, required, b) == oracle(f, mask, n, b)
        cases += 1
    end
    @show cases
    flush(stdout)
end
function built(
    T,
    policy;
    n = 1,
    idle = 0.0,
    reverse_order = false,
    site = 1 / 8,
    stress = false,
    donor = 1.0,
)
    g = FourierGrid((4n,), (one(T),))
    ps = map([(-1, 1), (1, 4)]) do (s, m)
        p = ParticleSet{1,T}(2n; q = s * 2.0^-20, m)
        for k = 1:n
            x = (4k - 3.5) / (4n)
            p.x[1][k] = x
            p.x[1][n+k] = s < 0 ? (stress ? x : site) : x + 2 / (4n)
        end
        p.weight .= 1
        p.weight[1:n] .= donor
        p.id .= (s < 0 ? 0 : 2n) .+ (1:2n)
        if !stress
            @assert n == 1
            # Add a consuming primary and a distant ion. Address it by storage order, not ID.
            push!(p.x[1], s < 0 ? 1 / 8 : 7 / 8)
            for v in p.v
                push!(v, 0)
            end
            push!(p.weight, 1)
            push!(p.tag, 0)
            push!(p.id, s < 0 ? 5 : 6)
            if s < 0
                p.v[2][2:3] .= (idle, 5 / 8)
                if reverse_order
                    reverse!(p.v[2], 2, 3)
                    reverse!(p.x[1], 2, 3)
                end
            end
        elseif s < 0
            p.v[2][n+1:end] .= 1 / 4
        end
        p
    end
    recombination = (
        rate = T(2^20),
        policy = :unequal_weight,
        rng = Xoshiro(32),
        neutral_transport = :ballistic,
    )
    opts = policy === :ballistic_residence ? (; residence_budget = 8n) : (;)
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = 0,
        cross_section = T(2^20),
        E_iz = T(1 / 8),
        recombination,
        reuse_products = policy,
        rng = Xoshiro(51),
        opts...,
    )
    return init!(st, ps), ps
end
function accepted(T, policy; opts...)
    run = built(T, policy; opts...)
    step!(run..., T(1 / 16))
    @assert run[1].last.events == 0
    step!(run..., T(1 / 16))
    return run
end
function damaged(T, policy, reverse_order, site, donor, dir)
    opts = (; reverse_order, site, donor)
    run = accepted(T, policy; opts...)
    @assert run[1].last.events == 1
    expected = deepcopy(H._checkpoint_state(run...))
    @assert expected.source.inner.species[1].v[2][reverse_order ? 1 : 2] == T(3 / 8)
    @assert length(expected.product_uses) == 1 && expected.product_uses[1].before[2] == T(5 / 8)
    # A valid continuation must survive writer validation and independent reader setup.
    raw = joinpath(dir, "orig")
    save_checkpoint(raw, run...)
    archive_run(raw * ".arc", run...; rng_seed = 51)
    step!(run..., T(1 / 32))
    next = H._checkpoint_state(run...)
    changed = deepcopy(expected)
    changed.source.inner.species[1].v[2][reverse_order ? 2 : 1] = one(T)
    serialize(raw * ".changed", changed)
    H.save_run(raw * ".changed.arc", changed, H.capture_metadata(rng_seed = 51))
    physically_possible = reverse_order && donor == 1 || !(policy === true || site < 1 / 4)
    for (loader, suffix) in ((load_checkpoint!, ""), (load_archive!, ".arc"))
        fresh = built(T, policy; opts...)
        loader(fresh..., raw * suffix)
        @assert same(expected, H._checkpoint_state(fresh...))
        step!(fresh..., T(1 / 32))
        @assert same(next, H._checkpoint_state(fresh...))
        initial = deepcopy(H._checkpoint_state(fresh...))
        refused = try
            loader(fresh..., raw * ".changed" * suffix)
            false
        catch e
            e isa ArgumentError && occursin("survivors require a chance", e.msg) || rethrow()
            true
        end
        unchanged = same(initial, H._checkpoint_state(fresh...))
        println((;
            T,
            policy,
            reverse_order,
            site,
            donor,
            kind = string(loader),
            physically_possible,
            refused,
            unchanged,
        ))
        if refused
            @assert unchanged
        else
            @assert same(changed, H._checkpoint_state(fresh...))
        end
        @assert refused != physically_possible || (!after && !refused)
    end
    flush(stdout)
end
function stress(n)
    run = accepted(Float64, :cell_local; n, stress = true)
    st = first(run)
    rec = deepcopy(H._checkpoint_state(run...))
    @assert length(rec.events) == n && isempty(rec.product_uses) && st.last.events == 0
    function replay()
        feedback, forced = H._ionizing_es_replay_products(st, rec.source, rec)
        if after
            e = rec.source.inner.species[1]
            H._ionizing_es_check_survivors(
                nothing,
                e,
                (n+1):n,
                nothing,
                nothing,
                "neutral product",
                forced,
            )
        end
        return feedback
    end
    replay()
    costs = [(@timed replay()) for k = 1:9]
    @assert same(rec, H._checkpoint_state(run...))
    ms = median(t.time * 1e3 for t in costs)
    println((;
        n,
        ms,
        bytes = minimum(t.bytes for t in costs),
        samples_ms = [t.time * 1e3 for t in costs],
        gc_ms = [t.gctime * 1e3 for t in costs],
    ))
    flush(stdout)
    ms
end
match_check()
after && include(joinpath(@__DIR__, "extra.jl"))
mktempdir() do dir
    for T in (Float64, Float32),
        policy in (:cell_local, true, :ballistic_residence),
        reverse_order in (false, true),
        site in (1 / 8, 3 / 16, 3 / 8),
        donor in (1, 2)

        damaged(T, policy, reverse_order, site, donor, dir)
    end
end
times = map(stress, (32, 64, 128))
@show Sys.maxrss() times[3] / times[1]
@assert times[3] <= 6times[1]
