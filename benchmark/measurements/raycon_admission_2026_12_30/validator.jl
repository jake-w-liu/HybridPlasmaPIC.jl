using HybridPlasmaPIC, Test, Serialization
oldtree, data = ARGS
empty!(ARGS)
push!(ARGS, "before", data)
text = read(
    joinpath(
        pwd(),
        "benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/dose/inventory/shared/inventory.jl",
    ),
    String,
)
Base.include_string(Main, first(split(text, "function damage")), "inventory_setup.jl")
Base.include_string(
    Main,
    "function same(" * first(split(last(split(text, "function same(")), "function bounds(")),
    "same.jl",
)
# Bind the old validator under private names in this disposable Julia process.
source = "src/io/toroidal_annulus_hybrid_checkpoint.jl"
normalized(s) = replace(s, "\r\n" => "\n")
original = normalized(read(joinpath(oldtree, source), String))
validator(s) =
    "function _tah_validate_checkpoint_locked(" * first(
        split(
            last(split(s, "function _tah_validate_checkpoint_locked(")),
            "# Canonical raw/archive writers",
        ),
    )
# Preserve the adjacent-row arithmetic and inventory functions of the
# original validator, including the four-element bounds tuple.
prefix = "function _tah_rf_difference_bounds("
part = first(split(last(split(original, prefix)), "# Electron feedback records"))
old = prefix * part * validator(original)
for name in (
    "difference_bounds",
    "proportions_fit",
    "neighbor_inventory",
    "surface_inventory",
    "opening_inventory",
)
    global old = replace(old, "_tah_rf_" * name => "_a271_rf_" * name)
end
old = replace(old, "_tah_validate_checkpoint_locked" => "_a253_prior_validate")
@assert !occursin("_tah_rf_pair_minimum", old)
@assert !occursin("_tah_ion_rf_first_work", old)
Base.include_string(H, old, "prior_validator.jl")

function timed(validate, st, saved)
    GC.gc(false)
    return @timed begin
        for _ = 1:3
            validate(saved, st)
        end
    end
end

function runpair(args)
    st, pop = initrun(args...)
    saved = deserialize(joinpath(data, "before", string(args[2]) * ".raw"))
    H._tah_acquire(st)
    try
        variants = (H._a253_prior_validate, H._tah_validate_checkpoint_locked)
        a = variants[1](saved, st)
        b = variants[2](saved, st)
        @test same(a, b)
        sample = map(v -> timed(v, st, saved), variants)
        for trial = 1:6, i in (isodd(trial) ? (1, 2) : (2, 1))
            cost = timed(variants[i], st, saved)
            println(
                "validate,",
                join(
                    (args[2], trial, i, cost.time, cost.bytes, cost.gctime, Int(Sys.maxrss())),
                    ",",
                ),
            )
        end
        flush(stdout)
    finally
        H._tah_release(st)
    end
end
@testset "Identical detached phase and validator timing" begin
    for args in CASES
        runpair(args)
    end
end
# Two live launches with three overlapping, nonidentical quadrature rows.
# Their schedules give an electron-only interval, two shared intervals,
# an ion-only interval and an inactive interval.
function interacting(T)
    c = setup((2.0, 1.0, 0.5), (4.0, 2.0, 0.25); T)
    opts = (; SURFACE..., flux_surfaces = (0.32, 0.4, 0.46))
    opts_i = (; SURFACE..., flux_surfaces = (0.33, 0.4, 0.48), ion_populations = (2 => 2, 3 => 1))
    e = electrons(c; feedback = opts, launch_energy = 3POWER * STEP)
    i = joint(
        c;
        pairs = (2 => 2, 3 => 1),
        scale = 0.5,
        feedback = opts_i,
        power_envelope = (times = (STEP, 4STEP), gains = (1, 1)),
    )
    pe = T(Q(c.base.T[1]) / i.ray.temperature)
    pop = [beams(c, 2, 2, 0.25, pe), beams(c, 1, 1, 0.5, pe)]
    plasma(c, pop, pe; rf_heating = e, ion_rf_heating = i)
end
@testset "Independent live schedules and surface quadratures" begin
    for T in (Float64, Float32)
        run = interacting(T)
        dst = interacting(T)
        for j = 1:5
            state = first(run)
            @test raycon_annulus_timestep(state, T(STEP)) == T(STEP)
            step!(run..., T(STEP))
            report = toroidal_annulus_diagnostics(run...)
            @test iszero(report.accounting_defect)
            @test !isempty(state.rf_feedback.samples) == (j <= 3)
            @test !isempty(state.ion_rf_phase.moments) == (2 <= j <= 4)
            p = joinpath(data, "testcase")
            for (write, load) in ((save_checkpoint, load_checkpoint!), (archive_run, load_archive!))
                write(p, run...)
                load(dst..., p)
                @test same(H._checkpoint_state(run...), H._checkpoint_state(dst...))
                step!(dst..., T(STEP))
            end
            println((;
                T,
                j,
                total = Float64(report.energy.kinetic),
                work = Float64(report.rf_heating.cumulative_work),
            ))
            flush(stdout)
        end
        step!(run..., T(STEP))
        @test same(H._checkpoint_state(run...), H._checkpoint_state(dst...))
    end
end
