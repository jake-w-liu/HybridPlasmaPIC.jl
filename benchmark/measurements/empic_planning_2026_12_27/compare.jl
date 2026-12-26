# Run once per revision with argument measure DIR. Check both directories in a fresh
# process with replay OLD_DIR NEW_DIR. Count deposits separately with argument count.
using HybridPlasmaPIC, Serialization, LinearAlgebra
Base.Experimental.@compiler_options optimize = 0 infer = false
const H = HybridPlasmaPIC
include("../../source_restart.jl")
Threads.nthreads() == 1 && BLAS.get_num_threads() == 1 || error("Use one Julia and BLAS thread")
H.FFTW.set_num_threads(1)
println((; julia = VERSION, cpu = Sys.CPU_NAME, fftw = pkgversion(H.FFTW)))
const DT = 1 / 64
const WEIGHTS = (field = 1, charge = 1, transport = 1, kick = 13)
const MOBILE = Bool[1, 1, 0]

function roster(T, copies)
    g = FourierGrid((64,), (T(4),))
    species = map([2, 5, 3], [-1, 1, -1]) do n, q
        p = ParticleSet{1,T}(n * copies; q, m = q > 0 ? 4 : 1)
        p.x[1] .= ((1:length(p.weight)) .- 0.5) .* (4 / length(p.weight))
        fill!(p.weight, T(1 / copies))
        p
    end
    return g, species
end

function proposal(grid, species, candidates; extra...)
    return plan_empic_schedule(
        grid,
        species,
        DT;
        mobile = MOBILE,
        species_dt_max = (0.34 * DT, 0.51 * DT, 0),
        n_sub_candidates = candidates,
        cost_weights = WEIGHTS,
        extra...,
    )
end

function build(name)
    g, p = roster(Float64, 256)
    plan = proposal(g, p, (6,))
    model = name == "planar" ? EMPIC1D : EMPIC
    s = model(g, p, plan; c = 1)
    (s isa EMPIC ? s.E[2] : s.Ey) .= cospi.((0:63) ./ 32) ./ 64
    init_empic!(s, p)
    return s, p
end
advance!(s, p) = step_empic!(s, p, DT)
diagnose(s, p) = electromagnetic_diagnostics(s, p)
stamp(t) = (round(t.time * 1e6; digits = 2), t.bytes)

function measure(name, directory)
    setup = @timed build(name)
    s, p = setup.value
    options = (species_dt_max = (0.34 * DT, 0.51 * DT, 0), n_sub_candidates = (3, 6))
    choose() = plan_empic_schedule(s, DT; options..., cost_weights = WEIGHTS)
    advance!(s, p)
    plan = choose()
    times = [stamp(@timed choose()) for _ = 1:31]
    steps = [stamp(@timed advance!(s, p)) for _ = 1:9]
    path = joinpath(directory, name)
    report = @timed diagnose(s, p)
    raw = @timed save_checkpoint(path, s, p)
    archive = @timed archive_run(path * ".archive", s, p; rng_seed = 0, normalization = "c=1")
    a, b = build(name), build(name)
    load = @timed load_checkpoint!(a..., path)
    restore = @timed load_archive!(b..., path * ".archive")
    serialize(path * ".diagnostics", report.value)
    advance!(s, p)
    save_checkpoint(path * ".next", s, p)
    return (;
        name,
        choice = plan.n_sub,
        setup = stamp(setup),
        times,
        steps,
        lifecycle = stamp.((report, raw, archive, load, restore)),
        peak = Sys.maxrss(),
    )
end

function witness(model, T)
    g, p = roster(T, 1)
    pick(counts; opts...) = proposal(g, p, counts; opts...)
    println((; model, T, chosen = pick((3, 6)).n_sub))
    for n in (3, 6)
        plan = pick((n,))
        s = model(g, p, plan; c = 1)
        init_empic!(s, p)
        H.planning_visits[] = 0
        advance!(s, p)
        visits = H.planning_visits[]
        @assert visits == 10 * (n + 1)
        println((; n, visits, plan.receipt.work, plan.receipt.cost))
    end
    try
        chosen = pick((3, 6); cost_budget = 418)
        println((; budget = 418, chosen.n_sub, chosen.receipt.cost))
    catch error
        error isa ArgumentError && occursin("no feasible", error.msg) || rethrow()
        println("Budget 418 rejected")
    end
end

if first(ARGS) == "count"
    # Count markers reaching the production deposition owner, then call its original
    # method. This instrumentation runs in a separate, untimed process.
    @eval HybridPlasmaPIC begin
        const planning_visits = Ref(0)
        function _empic_collection_charge!(rho, stage, work::_EMPICCollectionWork, target)
            planning_visits[] += sum(nparticles, work.staged)
            return invoke(
                _empic_collection_charge!,
                Tuple{Any,Any,Any,Any},
                rho,
                stage,
                work,
                target,
            )
        end
    end
    for T in (Float32, Float64), model in (EMPIC1D, EMPIC)
        witness(model, T)
    end
elseif first(ARGS) == "measure"
    mkdir(ARGS[2])
    for name in ("planar", "generic")
        mktempdir(dir -> measure(name, dir))
        GC.gc()
        println(measure(name, ARGS[2]))
    end
elseif first(ARGS) == "replay"
    for name in ("planar", "generic")
        for directory in ARGS[2:3]
            replay(name, directory)
        end
        for suffix in ("", ".diagnostics", ".next")
            states = [deserialize(joinpath(dir, name * suffix)) for dir in ARGS[2:3]]
            @assert same(states...)
        end
        println(name, " lifecycle matches across revisions")
    end
else
    error("Use count, measure or replay")
end
