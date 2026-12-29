include("boot.jl")
include(joinpath(pwd(), "test", "support", "TestSupport.jl"))
using .TestSupport
function fresh(kind)
    extreme = kind === :wide
    n = extreme ? 256 : 2048
    cells = extreme ? n : 64
    g = FourierGrid((cells,), (1.0,))
    species = map([(-2.0^-60, 1), (2.0^-60, 4)]) do (q, m)
        ps = ParticleSet{1,Float64}(n; q, m)
        ps.id .= (q < 0 ? 0 : n) .+ (1:n)
        ps.weight .= 1 / n
        if extreme
            ps.weight[2:end] .*= 2.0^-70
        elseif kind in (:partial, :ballistic)
            ps.weight[2:2:end] .*= 2
        end
        for j = 1:n
            ps.x[1][j] = (mod(j - 1, cells) + 0.5) / cells
        end
        ps
    end
    config = if kind in (:partial, :ballistic, :wide)
        extra = kind === :partial ? (;) : (; neutral_transport = :ballistic)
        rate = extreme ? 2.0^90 : 0.75
        recombination = (; rate, policy = :unequal_weight, rng = Xoshiro(812), extra...)
        (; neutral_inventory = 0, cross_section = 0, recombination)
    else
        species[1].v[2] .= 2.0
        cross_section =
            kind === :zero ? 1024 :
            kind === :stream ? 0.04 :
            (energy = (0, 4), cross_section = (0.04, 0.04), above_table = :hold)
        neutral_streams =
            ((fraction = 0.5, velocity = (0, -1, 0)), (fraction = 0.5, velocity = (0, 1, 0)))
        (; neutral_inventory = 4, cross_section, neutral_streams)
    end
    st = IonizingElectrostaticPIC(
        g,
        species;
        rng = Xoshiro(30),
        E_iz = kind === :zero ? 0 : 0.25,
        config...,
    )
    (init!(st, species), species)
end
function samples(f, kind, action)
    f()
    GC.gc()
    stats = [@timed(f()) for _ = 1:7]
    elapsed = [round(1000 * s.time, digits = 3) for s in stats]
    println(
        kind,
        " ",
        action,
        " ms=",
        sort(elapsed)[4],
        " bytes=",
        minimum(s.bytes for s in stats),
        " peak=",
        Sys.maxrss(),
        " samples=",
        elapsed,
    )
    flush(stdout)
end
function bench(kind)
    target = fresh(kind)
    initial = @timed fresh(kind)
    println(kind, " init ms=", 1000 * initial.time, " bytes=", initial.bytes)
    src = initial.value
    h = 1 / 256
    steps = kind in (:wide, :zero) ? 1 : 256
    step!(target..., h)
    setup = @timed for k = 1:(steps-1)
        step!(src..., h)
    end
    advance = @timed step!(src..., h)
    println(
        kind,
        " setup ms=",
        1000 * setup.time,
        " bytes=",
        setup.bytes,
        " final step ms=",
        1000 * advance.time,
        " bytes=",
        advance.bytes,
    )
    state = H._checkpoint_state(src...)
    d = electrostatic_diagnostics(src...)
    println(
        kind,
        " births=",
        d.total_ionization.events,
        " last=",
        d.last_ionization.events,
        " removals=",
        isnothing(src[1].recombination) ? 0 : d.recombination.total.events,
    )
    samples(() -> H._validate_checkpoint_state(state, src[1]), kind, "replay")
    samples(() -> electrostatic_diagnostics(src...), kind, "diagnose")
    directory = joinpath(ARGS[2], ARGS[1], string(kind))
    mkpath(directory)
    baseline = contents(state, d)
    for arch in (false, true)
        file = joinpath(directory, arch ? "archive" : "raw")
        save = () -> arch ? archive_run(file, src...; rng_seed = 3) : save_checkpoint(file, src...)
        recover = () -> arch ? load_archive!(target..., file) : load_checkpoint!(target..., file)
        samples(save, kind, arch ? "save_archive" : "save_raw")
        println(kind, " file size=", filesize(file))
        samples(recover, kind, arch ? "load_archive" : "load_raw")
        @assert isempty(
            differences(
                contents(H._checkpoint_state(target...), electrostatic_diagnostics(target...)),
                baseline,
            ),
        )
    end
    step!(src..., h)
    expected = contents(H._checkpoint_state(src...), electrostatic_diagnostics(src...))
    if ARGS[1] != "prior"
        for arch in (false, true)
            file = joinpath(ARGS[2], "prior", string(kind), arch ? "archive" : "raw")
            arch ? load_archive!(target..., file) : load_checkpoint!(target..., file)
            @assert isempty(
                differences(
                    contents(H._checkpoint_state(target...), electrostatic_diagnostics(target...)),
                    baseline,
                ),
            )
            step!(target..., h)
            @assert isempty(
                differences(
                    contents(H._checkpoint_state(target...), electrostatic_diagnostics(target...)),
                    expected,
                ),
            )
        end
    end
    println(kind, " OK")
    flush(stdout)
end
for kind in (:partial, :ballistic, :stream, :table, :wide, :zero)
    bench(kind)
end
