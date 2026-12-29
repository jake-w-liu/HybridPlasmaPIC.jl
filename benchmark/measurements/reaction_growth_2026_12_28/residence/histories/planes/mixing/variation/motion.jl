using HybridPlasmaPIC, Random, Serialization, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
using LinearAlgebra, FFTW
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@assert startswith(pathof(H), pwd())
@show VERSION pathof(H) Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
include(joinpath(pwd(), "benchmark", "source_restart.jl"))
const phase = only(ARGS)
@assert phase in ("original", "corrected")
function make(g::FourierGrid{D,T}, moments, seed, dim = 1; sign = 1) where {D,T}
    e = ParticleSet{D,T}(1; q = -1, m = 1)
    i = ParticleSet{D,T}(1; q = 1, m = 4)
    i.id[1] = 2
    for a = 1:D
        e.x[a][1] = i.x[a][1] = a == dim ? T(3 / 8) : T(1 / 8)
    end
    species = [e, i]
    nodes = CartesianIndices(g.n)
    W = map(I -> I[dim] <= 2 ? 1 : 2, nodes)
    wind = ntuple(c -> T(c == dim ? sign : 0), 3)
    gas = if moments
        (;
            neutral_cell_baths = map(
                w -> (inventory = w, velocity = wind, thermal_energy = zero(T)),
                W,
            ),
            neutral_cell_bath_transport = :ballistic_moments,
        )
    else
        (;
            neutral_cells = map(w -> (inventory = w, velocity = wind), W),
            neutral_cell_transport = :ballistic_periodic,
        )
    end
    coeff = T(1.2 / prod(g.n))
    st = IonizingElectrostaticPIC(
        g,
        species;
        rng = Xoshiro(seed),
        cross_section = coeff,
        E_iz = T(1 / 8),
        gas...,
    )
    return init!(st, species), species
end
function damage!(bad, moments, dim, shape, sign)
    row = [1, 2, 1, 2]
    before = vec(map(I -> Q(row[I[dim]]), CartesianIndices(shape)))
    after = vec(map(I -> Q(row[mod1(I[dim] - sign, 4)]), CartesianIndices(shape)))
    if moments
        parcel(w) =
            (mass = 5w, energy = 5w / 2, momentum = ntuple(c -> c == dim ? 5w * sign : Q(0), 3))
        bad.cell_bath_transport_opening .= parcel.(before)
        bad.cell_bath_remaining .= parcel.(after)
    else
        bad.cell_transport_opening .= before
        bad.cell_reservoir_phase.opening .= after
    end
    return bad
end
function trial(T, shape, dim, moments, sign)
    g = FourierGrid(shape, ntuple(_ -> one(T), length(shape)))
    seed = 17
    fresh() = make(g, moments, seed, dim; sign)
    h = T(1 / 4)
    good = fresh()
    foreach(_ -> step!(good..., h), 1:3)
    @test iszero(good[1].total.events)
    original = deepcopy(H._checkpoint_state(good...))
    bad = damage!(deepcopy(original), moments, dim, shape, sign)
    mktempdir() do dir
        arc = joinpath(dir, "arc")
        raw = joinpath(dir, "raw")
        archive_run(arc, good...; rng_seed = seed)
        meta = H.load_run(arc).meta
        step!(good..., h)
        @test (good[1].last.events, good[1].nextid) == (0, 3)
        for (load, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            dest = fresh()
            step!(dest..., h)
            before = deepcopy(H._checkpoint_state(dest...))
            serialize(raw, bad)
            H.save_run(arc, bad, meta)
            if phase == "original"
                load(dest..., path)
                save_checkpoint(joinpath(dir, "republished"), dest...)
                step!(dest..., h)
                @test (dest[1].last.events, dest[1].nextid) == (1, 5)
            else
                @test_throws "cannot increase cold cell variation" load(dest..., path)
                @test same(before, H._checkpoint_state(dest...))
            end
            serialize(raw, original)
            H.save_run(arc, original, meta)
            load(dest..., path)
            @test same(original, H._checkpoint_state(dest...))
            step!(dest..., h)
            @test same(H._checkpoint_state(good...), H._checkpoint_state(dest...))
            println("TRIAL ", (; T, shape, dim, moments, sign, load, phase))
        end
    end
    flush(stdout)
end
@testset "Periodic plateau variation" begin
    for T in (Float32, Float64),
        (n, d) in (((4,), 1), ((2, 4), 2), ((2, 2, 4), 3)),
        moments in (false, true),
        sign in (-1, 1)

        trial(T, n, d, moments, sign)
    end
end
@show Sys.maxrss()
