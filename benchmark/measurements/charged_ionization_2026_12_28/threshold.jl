using FFTW, HybridPlasmaPIC, LinearAlgebra, Random
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@assert Threads.nthreads() == FFTW.get_num_threads() == BLAS.get_num_threads() == 1
@assert VERSION == v"1.13.5"
println("Julia ", VERSION, " source ", pathof(HybridPlasmaPIC))

function challenge(io, ::Type{T}, mode, truth) where {T}
    Eiz = (1 + (7 / 128)^2) / 2
    e = ParticleSet{1,T}(4; q = -1, m = 1)
    ion = ParticleSet{1,T}(4; q = 1, m = 4)
    e.x[1] .= (1 / 4, 3 / 4, 3 / 8, 5 / 8)
    e.v[2] .= 1
    ion.id .+= 4
    ion.x[1] .= mode == "control" ? e.x[1] : (1 / 8, 7 / 8, 1 / 8, 7 / 8)
    e.weight .= ion.weight .= 1 / 4
    species = [e, ion]
    g = FourierGrid((4,), (one(T),))
    state = IonizingElectrostaticPIC(
        g,
        species;
        neutral_inventory = 1,
        shape = CIC(),
        cross_section = 1024,
        E_iz = Eiz,
        rng = Xoshiro(7676),
    )
    init!(state, species)
    worst = 0.0
    for n = 0:8
        rows = [row for row in truth if row[1] == mode && parse(Int, row[2]) == n]
        time, h, nb, groups, F = parse.(Float64, first(rows)[3:7])
        if n > 0
            step!(state, species, T(h))
        end
        d = electrostatic_diagnostics(state, species)
        @assert d.time == time && d.step == n && d.velocity_time_offset == -h / 2
        @assert d.last_ionization.events == nb
        @assert nparticles(e) == nparticles(ion) == 2 * groups
        @assert d.total_ionization.events == 2 * groups - 4
        @assert d.neutral_remaining == 1 - (2 * groups - 4) / 4
        @assert d.total_ionization.binding == Eiz * (2 * groups - 4) / 4
        @assert d.particle_charge == d.net_charge == 0 && d.nextid == 4 * groups + 1
        @assert all(==(1 / 4), e.weight) && all(==(1 / 4), ion.weight)
        @assert all(iszero, ion.v[2]) && all(iszero, e.v[3]) && all(iszero, ion.v[3])
        @assert all(iszero, state.inner.E[2]) && all(iszero, state.inner.E[3])
        E = state.inner.E[1]
        if mode == "control"
            @assert all(iszero, E) && iszero(d.total_ionization.events)
        elseif n == 8
            @assert E[2] < -0.10
        end
        @assert length(rows) == groups
        field_err = maximum(abs, E .- (0.0, F, 0.0, -F))
        for row in rows
            group = parse(Int, row[8])
            xe, xi, ve, vi, vy = parse.(Float64, row[9:13])
            for mirror = 0:1
                sign = 1 - 2 * mirror
                j = 2 * group - 1 + mirror
                @assert e.id[j] == (j <= 4 ? j : 2 * j - 1)
                @assert ion.id[j] == (j <= 4 ? j + 4 : 2 * j)
                expected = (mirror + sign * xe, mirror + sign * xi, sign * ve, sign * vi, vy)
                actual = (e.x[1][j], ion.x[1][j], e.v[1][j], ion.v[1][j], e.v[2][j])
                err = max(field_err, maximum(abs, actual .- expected))
                worst = max(worst, err)
                println(
                    io,
                    join(
                        (
                            T,
                            mode,
                            n,
                            time,
                            h,
                            d.last_ionization.events,
                            E...,
                            j,
                            actual...,
                            err,
                            512 * eps(T),
                        ),
                        ',',
                    ),
                )
                flush(io)
                @assert err < 512 * eps(T)
            end
        end
    end
    println(
        T,
        " ",
        mode,
        " max error ",
        worst,
        " limit ",
        512 * eps(T),
        " final field ",
        state.inner.E[1][2],
        " births ",
        state.total.events,
    )
end

out = only(ARGS)
truth = [split(s, ',') for s in readlines(joinpath(out, "truth.csv"))[2:end]]
path = joinpath(out, "threshold.csv")
ispath(path) && error("refusing to overwrite results")
open(path, "w") do io
    println(io, "type,mode,step,time,h,births,E1,E2,E3,E4,slot,xe,xi,ve,vi,vy,error,limit")
    for T in (Float64, Float32), mode in ("uniform", "variable", "control")
        challenge(io, T, mode, truth)
    end
end
println("peak bytes ", Sys.maxrss())
