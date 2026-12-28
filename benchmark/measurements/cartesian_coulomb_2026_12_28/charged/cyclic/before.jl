using LinearAlgebra
BLAS.set_num_threads(1)
include(
    joinpath(
        pwd(),
        "benchmark",
        "measurements",
        "cartesian_coulomb_2026_12_28",
        "charged",
        "portable",
        "header.jl",
    ),
)
println((;
    VERSION,
    project = Base.active_project(),
    julia_threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
    package = pathof(HybridPlasmaPIC),
    cuda = pkgversion(CUDA),
    gpu = CUDA.name(CUDA.device()),
))
flush(stdout)
function makehistory(T; active = true, triplet = false, n = 3)
    rows = map(1:2) do i
        ps = ParticleSet{1,T}(n; q = 2i - 3, m = i)
        ps.x[1] .= (0:(n-1)) .+ 0.25
        i == 1 && (ps.x[1][2] = T(0.25))
        i == 1 && triplet && (ps.x[1][3] = T(0.25))
        ps.v[3] .= T((2i - 3) / 4) .* (1:n)
        resident(ps)
    end
    coulomb = (;
        epsilon0 = 1,
        weight_to_number = 1,
        seed = 707,
        u_floor = 0.125,
        coulomb_log = [0.0625 0.5; 0.5 (active ? 0.25 : 0)],
    )
    st = cuda_electrostatic_stepper((n,), (T(n),), rows; dt = 1 / 64, shape = NGP(), coulomb)
    step!(step!(init!(st)))
end
for T in (Float32, Float64)
    st = makehistory(T)
    s = snapshot(st)
    src = s.coulomb_source
    ph = src.phase
    @assert (ph.pair_events, ph.triplets, ph.cross.pair_events, ph.cross.total_pair_events) ==
            (1, 0, 3, 6)
    bad = (; ph..., cross = (; ph.cross..., total_pair_events = 7))
    mktempdir() do d
        path = joinpath(d, "bad")
        archive = joinpath(d, "valid")
        archive_run(archive, st; rng_seed = 707)
        original = read(archive)
        serialize(path, (; s..., coulomb_source = (; src..., phase = bad)))
        load_checkpoint!(st, path)
        accepted = snapshot(st).coulomb_source.phase.cross.total_pair_events
        archive_run(archive, st; rng_seed = 707)
        overwritten = read(archive) != original
        next = snapshot(step!(st))
        println((;
            T,
            original = ph.cross.total_pair_events,
            accepted,
            overwritten,
            next = next.coulomb_source.phase.cross.total_pair_events,
        ))
        flush(stdout)
    end
end
