using Random, FFTW, LinearAlgebra, Serialization, HybridPlasmaPIC, Test
FFTW.set_num_threads(1)
BLAS.set_num_threads(1)
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
@assert realpath(pwd()) == realpath(pkgdir(H)) && VERSION >= v"1.13"
println(
    "version=",
    VERSION,
    " threads=",
    Threads.nthreads(),
    " BLAS=",
    BLAS.get_num_threads(),
    " pkg=",
    pathof(H),
)
flush(stdout)
function signature(st, s)
    rng = r -> ntuple(i -> getfield(r, i), 5)
    (
        map(p -> deepcopy((p.x, p.v, p.weight, p.id, p.tag)), s),
        deepcopy((st.inner.E, st.inner.ne)),
        rng(st.rng),
        st.elastic === nothing ? () : rng(st.elastic.rng),
        st.recombination === nothing ? () : rng(st.recombination.rng),
        electrostatic_diagnostics(st, s),
    )
end
function uniform(mode, T, seed, dir)
    g = FourierGrid((4, 2), (one(T), one(T)))
    species = map([(-1, 1), (1, 1836)]) do (q, m)
        ps = ParticleSet{2,T}(1; q, m)
        ps.x[1][1] = T(5 // 8)
        ps.x[2][1] = T(1 // 8)
        ps.weight[1] = T(1 // 32)
        ps.id[1] = q < 0 ? 1 : 2
        ps
    end
    row = (inventory = T(1), velocity = (T(dir), zero(T), zero(T)))
    profile = T[1, 1, 2, 2, 4, 0, 4, 0]
    config = if mode == :cells
        (;
            neutral_cells = [(; row..., inventory = x) for x in profile],
            neutral_cell_transport = :ballistic_periodic,
        )
    else
        (;
            neutral_cell_baths = [
                (; row..., inventory = x, thermal_energy = zero(T)) for x in profile
            ],
            neutral_cell_bath_transport = :ballistic_moments,
        )
    end
    st = IonizingElectrostaticPIC(
        g,
        species;
        cross_section = T(0.15),
        E_iz = T(0.125),
        rng = Xoshiro(seed),
        config...,
    )
    init!(st, species)
    return st, species
end
function contrast(T, mode, flat, action)
    dir = flat ? -1 : 1
    U = flat ? 79 / 64 : 65 / 64
    amount = flat ? 65 / 64 : 79 / 64
    p(w) = -expm1(-0.3w)
    lo, hi = minmax(p(U), p(amount))
    seed = findfirst(1:10000) do k
        rng = Xoshiro(k)
        draws = [rand(rng, T) for i = 1:4]
        return minimum(draws[1:3]) > 0.46 && lo + 0.002 < draws[4] < hi - 0.002
    end
    @test seed !== nothing
    fresh() = uniform(mode, T, seed, dir)
    good = fresh()
    for h in T[1/32, 1/32, 1/4]
        step!(good..., h)
    end
    st = first(good)
    @test st.total.events == 0
    saved = deepcopy(H._checkpoint_state(good...))
    edit = deepcopy(saved)
    data = (flat ? Q[79, 65, 113, 127] : Q[65, 79, 127, 113]) ./ 64
    if mode == :cells
        before, after = edit.cell_transport_opening, edit.cell_reservoir_phase.opening
        @test before[1] == Q(amount)
        before[1:4] = data
    else
        before, after = edit.cell_bath_transport_opening, edit.cell_bath_remaining
        @test before[1].mass == 1837Q(amount)
        before[1:4] =
            [(mass = 1837w, energy = 1837w / 2, momentum = (1837dir * w, Q(0), Q(0))) for w in data]
    end
    after[1:4] = deepcopy(circshift(before[1:4], dir))
    mktempdir() do folder
        arc, raw = joinpath(folder, "archive"), joinpath(folder, "raw")
        archive_run(arc, good...; rng_seed = seed)
        meta = H.load_run(arc).meta
        step!(good..., T(1 / 4))
        @test (st.total.events, st.nextid) == (flat ? (0, 3) : (1, 5))
        for (load, file) in ((load_checkpoint!, raw), (load_archive!, arc))
            dest = fresh()
            beginning = signature(dest...)
            serialize(raw, edit)
            H.save_run(arc, edit, meta)
            seen = nothing
            if action == "original"
                load(dest..., file)
                step!(dest..., T(1 / 4))
                seen = first(dest).total.events
                @test (first(dest).total.events, first(dest).nextid) == (flat ? (1, 5) : (0, 3))
            else
                @test_throws "cold cell drift" load(dest..., file)
                @test isequal(signature(dest...), beginning)
            end
            serialize(raw, saved)
            H.save_run(arc, saved, meta)
            load(dest..., file)
            step!(dest..., T(1 / 4))
            @test isequal(signature(dest...), signature(good...))
            println(
                "CHECK ",
                (; T, mode, dir, seed, action, load, valid = st.total.events, observed = seen),
            )
        end
        flush(stdout)
    end
end
@assert only(ARGS) in ("original", "fixed")
@testset "Cold cell drift" for T in (Float32, Float64),
    mode in (:cells, :moments),
    flat in (true, false)

    contrast(T, mode, flat, only(ARGS))
end
