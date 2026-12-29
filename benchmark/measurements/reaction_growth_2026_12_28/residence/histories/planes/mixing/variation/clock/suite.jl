module ProbePhase
const phase = only(ARGS)
@assert phase in ("original", "fixed")
folder = joinpath(ENV["COLD_STUDY"], "probe")
if phase == "original"
    mkdir(folder)
else
    @assert isdir(folder)
end
empty!(ARGS)
push!(ARGS, joinpath(ENV["COLD_STUDY"], "probe"), phase)
include("probe.jl")
end
module Cost
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const mode = ARGS[2]
const models = ["cells", "moving_cells", "warm_cells", "moving_warm_cells", "warm_gas", "streams"]
empty!(ARGS)
push!(ARGS, "measure", joinpath(ENV["COLD_STUDY"], mode == "fixed" ? "after" : "before"), models...)
include(joinpath(pwd(), "benchmark", "ionizing_electrostatic.jl"))
if mode == "fixed"
    for name in models
        for suffix in ("", ".next", ".diagnostics")
            @assert same(
                deserialize(joinpath(ENV["COLD_STUDY"], "before", name * suffix)),
                deserialize(joinpath(ENV["COLD_STUDY"], "after", name * suffix)),
            )
        end
        replay(Symbol(name), joinpath(ENV["COLD_STUDY"], "before"))
    end
end
const Q = Rational{BigInt}
function snapshot(label, f, repeats = 19)
    f()
    f()
    GC.gc()
    samples = map(_ -> @timed(f()), 1:repeats)
    median(x) = sort(x)[(length(x)+1)÷2]
    println((;
        label,
        median_us = median([round(Int, x.time * 1e6) for x in samples]),
        minbytes = minimum(x.bytes for x in samples),
        medianbytes = median([x.bytes for x in samples]),
        rss = Sys.maxrss(),
    ))
    flush(stdout)
end
function bench()
    n = CELLS
    g = FourierGrid((n,), (1.0,))
    for source in (:cells, :moving_cells)
        st, species = build(source)
        for _ = 1:4
            step!(st, species, STEP)
        end
        history = st.stream_history
        stock = st.neutral_streams
        rest =
            stock.reservoir === nothing ? H._ionizing_es_cell_inventory(st, history.used) :
            stock.reservoir.phase.opening
        snapshot((source, :bulk), () -> H._ionizing_es_stream_bulk(st, rest))
        snapshot((source, :batch), () -> H._ionizing_es_cell_batch(st, stock, species[1].x, rest))
        snapshot((source, :boundary), () -> H._ionizing_es_boundary(st))
    end
    q = [Q(1 + sin(i / 40)^2) for i = 1:n]
    q2 = [Q(1 + sin(i / 40)^2) * Q(1 + cos(i / 5)^2) * Q(1 + i / n) for i = 1:n]
    for (x, label) in ((q, :small), (q2, :large), (q2 ./ 37, :odd))
        snapshot((:round, label), () -> map(H._ionizing_es_round_down, x))
    end
    for moments in (false, true)
        v = (0.35, 0.0, 0.0)
        s = particles()
        cfg = if moments
            (;
                neutral_cell_baths = [
                    (; inventory = Float64(inventory), velocity = v, thermal_energy = 0) for
                    inventory in q
                ],
                neutral_cell_bath_transport = :ballistic_moments,
            )
        else
            (;
                neutral_cells = [
                    (; inventory = Float64(inventory), velocity = v) for inventory in q
                ],
                neutral_cell_transport = :ballistic_periodic,
            )
        end
        st = IonizingElectrostaticPIC(
            g,
            s;
            rng = Xoshiro(4),
            cross_section = 0.0,
            E_iz = 1.0,
            cfg...,
        )
        init!(st, s)
        for _ = 1:4
            step!(st, s, STEP)
        end
        name = moments ? "quiet_moments" : "quiet_cells"
        snapshot((name, :step), () -> step!(st, s, STEP), 9)
        snapshot((name, :diagnostics), () -> electrostatic_diagnostics(st, s), 9)
        snapshot(
            (name, :restore_validation),
            () -> H._validate_checkpoint_state(H._checkpoint_state(st, s), st),
            5,
        )
        path = joinpath(ENV["COLD_STUDY"], mode == "fixed" ? "after" : "before", name)
        save_checkpoint(path, st, s)
        archive_run(path * ".arc", st, s; rng_seed = 4)
        if mode == "fixed"
            before = joinpath(ENV["COLD_STUDY"], "before", name)
            @assert same(deserialize(path), deserialize(before))
            load_checkpoint!(st, s, before)
            @assert same(deserialize(path), H._checkpoint_state(st, s))
            load_archive!(st, s, before * ".arc")
            @assert same(deserialize(path), H._checkpoint_state(st, s))
        end
    end
end
bench()
end
