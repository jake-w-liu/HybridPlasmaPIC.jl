using FFTW, HybridPlasmaPIC, LinearAlgebra, Random
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@assert Threads.nthreads() == FFTW.get_num_threads() == BLAS.get_num_threads() == 1
@assert VERSION == v"1.13.5"
println("Julia ", VERSION, " source ", pathof(HybridPlasmaPIC))
flush(stdout)

function run_passage(io, grid, truth, seed)
    electron = ParticleSet{1,Float64}(1; q = -2, m = 1)
    ion = ParticleSet{1,Float64}(1; q = 2, m = 4)
    electron.x[1][1], ion.x[1][1] = 1 / 4, 1 / 8
    ion.id[1] = 2
    species = [electron, ion]
    state = IonizingElectrostaticPIC(
        grid,
        species;
        neutral_inventory = 1,
        shape = CIC(),
        cross_section = 4,
        E_iz = 1 / 64,
        rng = Xoshiro(seed),
    )
    init!(state, species)
    branch = 0
    for step = 1:8
        step!(state, species, 1 / 4)
        if !iszero(state.last.events)
            @assert state.last.events == 1 && branch == 0
            branch = step
        end
        @assert state.total.events == (branch > 0)
    end
    d = electrostatic_diagnostics(state, species)
    event = Int(branch > 0)
    @assert d.step == 8 && d.time == 2 && d.velocity_time_offset == -1 / 8
    @assert d.particle_charge == d.net_charge == 0 && d.nextid == 3 + 2event
    @assert d.total_ionization.binding == event // 64 && d.neutral_remaining == 1 - event
    @assert nparticles(electron) == nparticles(ion) == 1 + event
    @assert all(==(1.0), electron.weight) && all(==(1.0), ion.weight)
    @assert all(j -> electron.id[j] == 2j - 1 && ion.id[j] == 2j, 1:(1+event))
    @assert all(p -> all(iszero, p.v[2]) && all(iszero, p.v[3]), species)
    @assert all(iszero, state.inner.E[2]) && all(iszero, state.inner.E[3])
    @assert haskey(truth, branch)
    function coordinates(j)
        j > 1 + event && return (0.0, 0.0, 0.0, 0.0)
        return (electron.x[1][j], electron.v[1][j], ion.x[1][j], ion.v[1][j])
    end
    E = state.inner.E[1]
    values = (E..., d.field, coordinates(1)..., coordinates(2)...)
    err = maximum(abs, values .- truth[branch])
    println(io, join((seed, branch, values..., err), ','))
    @assert err < 1024 * eps()
    return err
end

function study(out)
    grid = FourierGrid((4,), (1.0,))
    truth = Dict{Int,NTuple{13,Float64}}()
    for line in readlines(joinpath(out, "truth.csv"))[2:end]
        row = split(line, ',')
        truth[parse(Int, row[1])] = Tuple(parse.(Float64, row[3:end]))
    end
    path = joinpath(out, "passage.csv")
    ispath(path) && error("refusing to overwrite")
    open(path, "w") do io
        println(io, "seed,branch,E0,E1,E2,E3,W,xe,ve,xi,vi,xen,ven,xin,vin,maxerror")
        worst = 0.0
        start = time()
        for j = 1:8192
            seed = 76760000 + j
            try
                worst = max(worst, run_passage(io, grid, truth, seed))
            catch
                println(stderr, "failed seed ", seed)
                rethrow()
            end
            if j % 1024 == 0
                flush(io)
                println(
                    j,
                    " seeds, elapsed ",
                    time() - start,
                    " s, worst absolute error ",
                    worst,
                    ", peak bytes ",
                    Sys.maxrss(),
                )
                flush(stdout)
            end
        end
    end
end

study(only(ARGS))
