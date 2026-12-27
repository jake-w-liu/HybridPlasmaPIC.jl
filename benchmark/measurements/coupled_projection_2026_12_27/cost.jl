using HybridPlasmaPIC, FFTW, Random, Test
Threads.nthreads() == 1 || error("Use one Julia thread")
FFTW.set_num_threads(1)
const STEP = 1 / 512
const PROFILES = (
    ((8,), Float64, CIC(), (;)),
    ((4, 8), Float32, TSC(), (; spectral_plan = :fixed_radix2_v1)),
    ((4, 4, 4), Float64, PCS(), (; extended_spectral_range = :integer_fft_v1)),
)
function setup(n, T, shape, plan, stable)
    rng = Xoshiro(42)
    D = length(n)
    species = map([(-1, 1), (1, 4)]) do (q, m)
        p = ParticleSet{D,T}(64; q, m)
        foreach(x -> rand!(rng, x), p.x)
        for v in p.v
            randn!(rng, v)
            v ./= 16
        end
        p.weight .= T(1 / 64)
        p
    end
    pair = D == 2 ? :projected_euler_heun_icn_v1 : :projected_euler_heun_v1
    domain = shape isa PCS ? :pcs_continuous_v1 : :cic_tsc_continuous_v1
    option = stable ? (; source_projection = :stable_v1) : (;)
    control = (;
        pair,
        metric = :component_max_v1,
        domain,
        atol = (x = 1, v = 1, E = 1, B = 1, clock = 1e-5),
        rtol = (x = 0, v = 0, E = 0, B = 0, clock = 0),
        h_min = STEP / 16,
        h_max = STEP / 2,
        max_trials = 1000,
        max_force_evals = 10^6,
        max_deposits = 10^7,
        max_fft_calls = 10^5,
        max_report_cells = 10^7,
        plan...,
        option...,
    )
    g = FourierGrid(n, ntuple(_ -> one(T), D))
    st = EMPIC(
        g,
        species;
        shape,
        species_dt = [STEP, STEP],
        event_budget = 64,
        c = 1,
        error_control = control,
    )
    for I in CartesianIndices(n)
        st.E[2][I] = sinpi(2 * (I[1] - 1) / n[1]) / 16
    end
    return init_empic!(st, species), species
end
function sample(n, T, shape, plan, stable, trial, directory)
    function measure(fn, op)
        t = @timed fn()
        trial > 0 && println(
            join(
                (length(n), stable, trial, op, 1e3t.time, 1e3t.gctime, t.bytes, Sys.maxrss()),
                '\t',
            ),
        )
        return t.value
    end
    run = measure(:setup) do
        setup(n, T, shape, plan, stable)
    end
    step_empic!(run..., T(STEP))
    measure(() -> step_empic!(run..., T(STEP)), :step)
    report = measure(() -> electromagnetic_diagnostics(run...), :diagnostics)
    @test iszero(report.accounting_defect)
    path = joinpath(directory, "state")
    measure(() -> save_checkpoint(path, run...), :save)
    fresh = setup(n, T, shape, plan, stable)
    measure(() -> load_checkpoint!(fresh..., path), :load)
    st, rows = run
    @test all(isequal.(st.E, first(fresh).E))
    @test all(isequal.(st.B, first(fresh).B))
    return (st.E..., st.B..., st.J..., rows[1].x..., rows[2].x..., rows[1].v..., rows[2].v...),
    report.cumulative_costs
end
function compare(directory)
    println("D\tstable\ttrial\top\tms\tgc_ms\tbytes\tpeak_process_bytes")
    for (n, T, shape, plan) in PROFILES, trial = 0:5
        old, new = map(isodd(trial) ? (false, true) : (true, false)) do stable
            sample(n, T, shape, plan, stable, trial, directory)
        end
        @test old[2] == new[2]
        difference = maximum(maximum(abs, a .- b) for (a, b) in zip(old[1], new[1]))
        @test difference <= 128eps(T)
        println((; n, T, trial, difference, costs = old[2]))
        flush(stdout)
    end
end
@testset "Paired projection costs" begin
    mktempdir(compare)
end
