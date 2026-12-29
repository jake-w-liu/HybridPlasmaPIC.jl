using HybridPlasmaPIC, Test, Random, Serialization, Statistics
const H = HybridPlasmaPIC
function source(T, dims; n = 4, fed = false)
    shape = dims == 2 ? (n, 2) : (n, 2, 2)
    g = FourierGrid(shape, ntuple(d -> one(T), dims))
    ps = map([(-1, 1), (1, 4)]) do (q, m)
        v = ParticleSet{dims,T}(1; q, m)
        v.id[1] = q > 0 ? 2 : 1
        v.x[1][1] = T(1 / 2n)
        v.x[2][1] = T(3 / 4)
        dims > 2 && (v.x[3][1] = T(1 / 4))
        v.weight[1] = 1
        v
    end
    cells = [(; inventory = (j == 1 ? 8 : 0), velocity = (1, 0, 0)) for j = 1:prod(shape)]
    options =
        fed ?
        (;
            neutral_cell_supply = [j == 1 ? 1 : 0 for j in eachindex(cells)],
            neutral_cell_exhaust = fill(0.5, length(cells)),
        ) : (;)
    st = init!(
        IonizingElectrostaticPIC(
            g,
            ps;
            neutral_cells = cells,
            neutral_cell_transport = :ballistic_periodic,
            cross_section = 2^20,
            E_iz = 1 / 8,
            rng = Xoshiro(93),
            options...,
        ),
        ps,
    )
    for i = 1:3
        step!(st, ps, T(1 / n))
    end
    @assert st.total.events == 0
    st, ps
end
function displace(s, n)
    phase = s.cell_reservoir_phase
    moved = circshift(s.cell_transport_opening, n)
    opening = circshift(phase.opening, n)
    return (; s..., cell_transport_opening = moved, cell_reservoir_phase = (; phase..., opening))
end
function challenge(T, D)
    original = source(T, D)
    s = H._checkpoint_state(original...)
    wrong = displace(s, 4)
    step!(original..., T(1 / 4))
    @test original[1].total.events == 0 && original[1].nextid == 3
    mktempdir() do dir
        file = joinpath(dir, "state")
        archive_run(file, original...; rng_seed = 93)
        meta = H.load_run(file).meta
        for (write!, loader) in
            ((serialize, load_checkpoint!), ((p, x) -> H.save_run(p, x, meta), load_archive!))
            dest = source(T, D)
            write!(file, s)
            loader(dest..., file)
            @test isequal(H._checkpoint_state(dest...), s)
            write!(file, wrong)
            try
                loader(dest..., file)
            catch err
                err isa ArgumentError || rethrow()
                @test !ORIGINAL
                println((; T, D, loader, status = :refused, err.msg))
                @test occursin("net source budget", err.msg)
                @test isequal(H._checkpoint_state(dest...), s)
                step!(dest..., T(1 / 4))
                @test isequal(H._checkpoint_state(dest...), H._checkpoint_state(original...))
                continue
            end
            step!(dest..., T(1 / 4))
            println((;
                T,
                D,
                loader,
                status = :accepted,
                expected = 3,
                actual = dest[1].nextid,
                events = dest[1].total.events,
            ))
            @test ORIGINAL
            @test dest[1].total.events == 1 && dest[1].nextid == 5
        end
    end
end
function cost(n, fed)
    run = source(Float64, 2; n, fed)
    s = H._checkpoint_state(run...)
    f = () -> H._validate_checkpoint_state(s, run[1])
    f()
    results = [(@timed f()) for i = 1:21]
    println((; n, fed, times = map(x -> x.time, results), allocations = map(x -> x.bytes, results)))
    println((;
        n,
        fed,
        validate = median(map(x -> x.time, results)),
        bytes = median(map(x -> x.bytes, results)),
        rss = Sys.maxrss(),
    ))
end
@testset "Transported cold stock" begin
    for T in (Float32, Float64), D in (2, 3)
        challenge(T, D)
    end
    for fed in (false, true)
        cost(256, fed)
    end
end
