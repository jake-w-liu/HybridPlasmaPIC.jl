using HybridPlasmaPIC, Serialization, Test
const H = HybridPlasmaPIC
module ShearCost
using HybridPlasmaPIC
init = read("benchmark/model_steps.jl", String)
Base.include_string(
    @__MODULE__,
    first(split(init, "function static_composite()")),
    "benchmark/model_steps.jl",
)
function setup()
    _, count, _, (st, _) = sheared_hybrid()
    @assert count == 27000
    return st
end
end
module AnnulusCost
using HybridPlasmaPIC
init = read("benchmark/annulus_step.jl", String)
Base.include_string(
    @__MODULE__,
    first(split(init, "# The numbers of a report")),
    "benchmark/annulus_step.jl",
)
function setup(case)
    st = first(load(case, Float64))
    @assert length(only(st.owners).weight) == 7488
    return st
end
end
# Rational/BigInt-bearing annular structs have no structural == across
# processes. Compare types, axes and every serialized leaf individually.
function identical(@nospecialize(a), @nospecialize(b))
    type = typeof(a)
    type === typeof(b) || return false
    isequal(a, b) && return true
    (a isa Number || a isa AbstractString || a isa Symbol || a isa Type || isbitstype(type)) &&
        return false
    a isa AbstractArray && return axes(a) == axes(b) && all(identical(x, y) for (x, y) in zip(a, b))
    isstructtype(type) && fieldcount(type) > 0 || return false
    for i = 1:fieldcount(type)
        if !identical(getfield(a, i), getfield(b, i))
            println("unequal ", type, " field ", fieldname(type, i))
            return false
        end
    end
    return true
end
const mode, experiment, base = ARGS
@assert realpath(pkgdir(HybridPlasmaPIC)) == realpath(pwd())
@assert mode in ("old", "new")
@assert experiment in ("primary", "repeat", "save")
const replicate = experiment == "repeat"
mkpath(base)
const old = mode == "old"

function measure(f, label, operation, trial)
    info = @timed f()
    trial > 0 && println(join((label, operation, trial, info.time, info.bytes, Sys.maxrss()), '\t'))
    experiment != "primary" &&
        trial > 0 &&
        println(
            join(
                (
                    "timer",
                    label,
                    operation,
                    trial,
                    info.time,
                    info.gctime,
                    info.bytes,
                    Sys.maxrss(),
                ),
                '\t',
            ),
        )
    info.value
end
function run_one(setup, diag, case, h, trial, dir)
    st = measure(setup, case, "setup", trial)
    measure(() -> step!(st, st.owners, h), case, "step", trial)
    observed = measure(() -> diag(st), case, "diag", trial)
    @assert observed.step == st.step
    raw = joinpath(dir, "raw")
    archive = joinpath(dir, "archive")
    other = setup()
    for (label, file, save, load!) in (
        ("raw", raw, save_checkpoint, load_checkpoint!),
        (
            "archive",
            archive,
            (path, model) -> archive_run(path, model; rng_seed = 251),
            load_archive!,
        ),
    )
        measure(() -> save(file, st), case, label * "_save", trial)
        measure(() -> load!(other, file), case, label * "_restore", trial)
        @assert isequal(st.fields, other.fields) && isequal(st.beta, other.beta)
        @assert all(
            isequal(a.x, b.x) && isequal(a.v, b.v) for (a, b) in zip(st.owners, other.owners)
        )
        trial == 1 && println(case, " ", label, " file bytes ", filesize(file))
    end
    if trial == 5
        record = deserialize(raw)
        @assert identical(record, load_run(archive).state)
        path = joinpath(base, "warm_" * case)
        if old
            if replicate
                @assert identical(deserialize(path), record)
            else
                save_checkpoint(path, st)
            end
        else
            prior = deserialize(path)
            if case == "shear"
                @assert prior.schema === 2 && record.schema === 3
                @assert isequal(prior.last_report, H._sheared_modal_receipt(st, prior.beta))
                @assert isequal(prior.configuration, H._sh_configuration(st, 2))
                prior = merge(
                    prior,
                    (
                        schema = 3,
                        configuration = record.configuration,
                        last_report = record.last_report,
                    ),
                )
            end
            @assert identical(prior, record)
            load_checkpoint!(other, path)
            step!(st, st.owners, h / 2)
            step!(other, other.owners, h / 2)
            save_checkpoint(raw, st)
            save_checkpoint(archive, other)
            @assert identical(deserialize(raw), deserialize(archive))
            println(case, " paired state and unequal continuation match")
        end
    end
    flush(stdout)
end
if experiment != "save"
    println("case\toperation\ttrial\tseconds\tbytes\trss")
    mktempdir() do dir
        for (setup, diag, name, h) in (
            (ShearCost.setup, sheared_hybrid_diagnostics, "shear", 1 / 64),
            (
                () -> AnnulusCost.setup("circular"),
                toroidal_annulus_diagnostics,
                "circular",
                1 / 4096,
            ),
            (() -> AnnulusCost.setup("shaped"), toroidal_annulus_diagnostics, "shaped", 1 / 4096),
        )
            for trial = 0:5
                run_one(setup, diag, name, h, trial, dir)
            end
        end
    end
    println("peak=", Sys.maxrss())
    @assert Sys.maxrss() < 4 * 1024^3
end
function cube_writer(T)
    n = (7, 7, 7)
    function make()
        mesh = PeriodicShearGrid(FourierGrid(n, T.(n)); amplitude = 0.25)
        p = ParticleSet{3,T}(prod(n))
        load_sheared_uniform!(p, mesh; number_density = 1)
        return init!(ShearedPeriodicHybridPIC(mesh, [p]; Te = 0.5, div_atol = 1024eps(T)))
    end
    st = make()
    raw = joinpath(base, "old_cube_" * string(T))
    arc = raw * "arc"
    if old
        if replicate
            @assert identical(deserialize(raw), H._checkpoint_state(st, st.owners))
            @assert identical(load_run(arc).state, deserialize(raw))
        else
            save_checkpoint(raw, st)
            archive_run(arc, st; rng_seed = 251)
        end
        println(
            "historical cube ",
            T,
            " max spurious J=",
            maximum(a -> maximum(abs, a), st.fields.J),
            " max spurious gradp=",
            maximum(a -> maximum(abs, a), st.fields.gradp),
        )
        return
    end
    expected = H._checkpoint_state(st, st.owners)
    @test all(a -> all(iszero, a), (st.fields.E..., st.fields.J..., st.fields.gradp...))
    prior = deserialize(raw)
    @test prior.schema === 2
    for (name, loader) in ((raw, load_checkpoint!), (arc, load_archive!))
        target = make()
        step!(target, target.owners, T(1 / 16))
        loader(target, name)
        @test isequal(H._checkpoint_state(target, target.owners), expected)
        changed = deepcopy(prior)
        changed.fields.J[1][1] = T(1)
        @test_throws "refresh gate" H._restore_checkpoint_state!(target, target.owners, changed)
        @test isequal(H._checkpoint_state(target, target.owners), expected)
    end
    println(
        "cube ",
        T,
        " restored from raw and archive legacy noise to the exact current-free state",
    )
end
if experiment != "save"
    foreach(cube_writer, (Float32, Float64))
end

function alternating(dir)
    raw = joinpath(base, "warm_circular")
    arc = joinpath(dir, "repeat")
    target = AnnulusCost.setup("circular")
    load_checkpoint!(target, raw)
    archive_run(arc, target; rng_seed = 251)
    @assert identical(deserialize(raw), load_run(arc).state)
    for trial = 0:25
        order = isodd(trial) ? (1, 2) : (2, 1)
        for i in order
            if i == 1
                measure(() -> load_checkpoint!(target, raw), "holdout", "raw_restore", trial)
            else
                measure(() -> load_archive!(target, arc), "holdout", "archive_restore", trial)
            end
        end
    end
    check = joinpath(dir, "check")
    save_checkpoint(check, target)
    @assert identical(deserialize(check), deserialize(raw))
    println(
        "holdout identical state after 25 alternating pairs of raw and archive loads, RSS ",
        Sys.maxrss(),
    )
    @assert Sys.maxrss() < 4 * 1024^3
end

replicate && mktempdir(alternating)

function hold_saves(dir)
    st = ShearCost.setup()
    input = joinpath(base, "warm_shear")
    prior = deserialize(input)
    load_checkpoint!(st, input)
    expected = H._checkpoint_state(st, st.owners)
    if !old
        @assert prior.schema === 2 && expected.schema === 3
        @assert isequal(prior.last_report, H._sheared_modal_receipt(st, prior.beta))
        @assert isequal(prior.configuration, H._sh_configuration(st, 2))
        prior = merge(
            prior,
            (
                schema = 3,
                configuration = expected.configuration,
                last_report = expected.last_report,
            ),
        )
    end
    @assert identical(prior, expected)
    raw = joinpath(dir, "raw")
    arc = joinpath(dir, "arc")
    for trial = 0:25
        for i in (isodd(trial) ? (1, 2) : (2, 1))
            if i == 1
                measure(() -> save_checkpoint(raw, st), "holdout_shear", "raw_save", trial)
            else
                measure(
                    () -> archive_run(arc, st; rng_seed = 251),
                    "holdout_shear",
                    "archive_save",
                    trial,
                )
            end
        end
    end
    @assert identical(expected, deserialize(raw)) && identical(expected, load_run(arc).state)
    @assert Sys.maxrss() < 4 * 1024^3
    println("holdout shear raw and archive complete with exact records, peak ", Sys.maxrss())
end
experiment == "save" && mktempdir(hold_saves)

if !old && experiment != "save"
    include("fresh.jl")
end
