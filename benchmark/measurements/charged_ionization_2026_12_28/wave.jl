# Physical validation for the charged D1, cold, scalar-area source row of P36.
using FFTW, HybridPlasmaPIC, LinearAlgebra, Random

BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
const SMALL = 2.0^-18
const LARGE = 2.0^-7

# Independent observer using the published nodal field. Only the measured state enters here.
function centered(p, j, E, h)
    z = length(E) * p.x[1][j]
    l = floor(Int, z)
    a = z - l
    left = mod1(l + 1, length(E))
    right = mod1(l + 2, length(E))
    acceleration = p.q / p.m * ((1 - a) * E[left] + a * E[right])
    return p.v[1][j] + h / 2 * acceleration
end

function check_new_pairs(state, species, before, h, A)
    e, ion = species
    after = nparticles(e)
    E = first(state.inner.E)
    @assert after == nparticles(ion)
    @assert after - before == state.last.events
    prime = 0.0
    for j = (before+1):after
        @assert e.x[1][j] == ion.x[1][j]
        @assert e.id[j] == 2j - 1 && ion.id[j] == 2j
        @assert e.weight[j] == ion.weight[j] == first(e.weight)
        for p in (e, ion)
            prime = max(prime, abs(centered(p, j, E, h)) / A)
            @assert iszero(p.v[2][j]) && iszero(p.v[3][j])
        end
    end
    @assert prime <= 32 * eps(Float64)
    return prime
end

function observe(state, species, N, M, h, A, T, maxprime)
    E, Ey, Ez = state.inner.E
    e, ion = species
    d = electrostatic_diagnostics(state, species)
    nb = nparticles(e) - N
    b = nb / N
    @assert 0 < nb < N && nb == nparticles(ion) - N == d.total_ionization.events
    @assert d.total_ionization.neutral == nb // N
    @assert d.total_ionization.binding == (3 * nb) // (8 * N)
    @assert d.neutral_remaining == (N - nb) // N
    @assert d.nextid == 2 * (N + nb) + 1
    @assert d.net_charge == d.particle_charge == 0
    @assert d.time == T && d.step == T / h && d.velocity_time_offset == -h / 2
    @assert all(iszero, Ey) && all(iszero, Ez) && any(!iszero, E)
    @assert all(j -> e.id[j] == j && ion.id[j] == j + N, 1:N)
    @assert all(==(1 / N), e.weight) && all(==(1 / N), ion.weight)
    @assert all(iszero, ion.v[2]) && all(iszero, ion.v[3]) && all(iszero, e.v[3])
    @assert all(iszero, view(e.v[2], (N+1):(N+nb)))
    @assert count(!=(1.0), view(e.v[2], 1:N)) == nb

    F = 2 * sum(j -> E[j] * sinpi(2 * (j - 1) / M), 1:M) / (A * M)
    W = 2 * sum(abs2, E) / (M * A^2)
    Q = C = twice_excess = recoil_y = 0.0
    crossings = 0
    for j = 1:(N+nb)
        ve, vi = centered(e, j, E, h), centered(ion, j, E, h)
        v = ve * sinpi(2 * e.x[1][j])
        Q += v - vi * sinpi(2 * ion.x[1][j])
        twice_excess += ve^2 + 4 * vi^2
        if j > N
            C += v
        else
            crossings += floor(Int, M * e.x[1][j]) != floor(Int, M * (j - 0.5) / N)
            vy = e.v[2][j]
            if vy != 1.0
                @assert 0.49 < vy < 0.51
                twice_excess += (vy - 0.5) * (vy + 0.5)
                recoil_y += 1 - vy
            end
        end
    end
    Q *= 2 / (N * A)
    C *= 2 / (N * A)
    defect = 2 * twice_excess / (N * A^2) + W - 1
    recoil = abs(recoil_y / N - Float64(d.total_ionization.recoil[2]))
    loss = abs(Float64(d.total_ionization.kinetic_loss - d.total_ionization.binding))
    @assert recoil <= 1e-13 && loss <= 1e-13
    @assert all(isfinite, (F, Q, C, b, W, defect))
    return (;
        T,
        F,
        Q,
        C,
        b,
        W,
        defect,
        maxprime,
        recoil,
        loss,
        crossings,
        nb,
        peak_field = maximum(abs, E),
    )
end

function evolve(io, N, M, inverse_h, A, seed, times)
    h = 1 / inverse_h
    grid = FourierGrid((M,), (1.0,))
    e = ParticleSet{1,Float64}(N; q = -1, m = 1)
    ion = ParticleSet{1,Float64}(N; q = 1, m = 4)
    for j = 1:N
        x = (j - 0.5) / N
        e.x[1][j] = ion.x[1][j] = x
        e.weight[j] = ion.weight[j] = 1 / N
        e.v[1][j] = A * sinpi(2 * x)
        e.v[2][j] = 1.0
        ion.id[j] = N + j
    end
    species = [e, ion]
    state = IonizingElectrostaticPIC(
        grid,
        species;
        shape = CIC(),
        neutral_inventory = 1,
        cross_section = 1,
        E_iz = 3 / 8,
        rng = Xoshiro(seed),
    )
    init!(state, species)
    @assert all(field -> all(iszero, field), state.inner.E)
    maxprime = 0.0
    for n = 1:round(Int, last(times) / h)
        before = nparticles(e)
        step!(state, species, h)
        maxprime = max(maxprime, check_new_pairs(state, species, before, h, A))
        if n * h in times
            obs = observe(state, species, N, M, h, A, n * h, maxprime)
            println(io, join((N, M, inverse_h, A, seed, values(obs)...), ','))
            flush(io)
        end
    end
end

function ensembles(io)
    println(
        io,
        "N,M,inverse_h,A,seed,T,F,Q,C,b,W,defect,maxprime,recoil,loss,crossings,nb,peak_field",
    )
    tasks = [
        (16384, 32, 8, SMALL, 32, [0.5, 1.0]),
        (16384, 32, 16, SMALL, 32, [0.5]),
        (16384, 32, 32, SMALL, 32, [0.5, 1.0, 2.5]),
        (16384, 32, 64, SMALL, 32, [0.5]),
        (16384, 4, 16, SMALL, 32, [0.5]),
        (16384, 8, 16, SMALL, 32, [0.5]),
        (16384, 16, 16, SMALL, 64, [0.5]),
        (1024, 16, 16, SMALL, 64, [0.5]),
        (4096, 16, 16, SMALL, 64, [0.5]),
        (8192, 32, 32, LARGE, 16, [1.0, 2.5]),
    ]
    for (N, M, inverse_h, A, repeats, times) in tasks
        elapsed = @timed for j = 1:repeats
            seed = 760000 + N + j + (A == LARGE ? 100000 : 0)
            try
                evolve(io, N, M, inverse_h, A, seed, times)
            catch
                println(stderr, "failure ", (; N, M, inverse_h, A, seed, times))
                rethrow()
            end
        end
        println(
            "ensemble ",
            (; N, M, inverse_h, A, repeats, times),
            " wall_s=",
            elapsed.time,
            " allocated_bytes=",
            elapsed.bytes,
            " peak_bytes=",
            Sys.maxrss(),
        )
        flush(stdout)
    end
end

function runstudy(out)
    @assert VERSION == v"1.13.5"
    @assert Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
    println(
        "Julia ",
        VERSION,
        " project ",
        Base.active_project(),
        " path ",
        pathof(HybridPlasmaPIC),
    )
    println(
        "threads ",
        Threads.nthreads(),
        " BLAS ",
        BLAS.get_num_threads(),
        " FFTW ",
        FFTW.get_num_threads(),
        " FFTW.jl ",
        pkgversion(FFTW),
        " CPU ",
        Sys.CPU_NAME,
    )
    flush(stdout)
    raw = joinpath(out, "wave.csv")
    ispath(raw) && error("refusing to overwrite output")
    open(ensembles, raw, "w")
end

runstudy(only(ARGS))
include(joinpath(@__DIR__, "score.jl"))
score(only(ARGS))
