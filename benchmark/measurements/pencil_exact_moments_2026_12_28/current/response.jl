using HybridPlasmaPIC, MPI, PencilArrays, PencilFFTs, Test
include(joinpath(pwd(), "test/support/pencil_fields.jl"))
const HPIC = HybridPlasmaPIC
const COMM = MPI.COMM_WORLD
const RANKS = Int(MPI.Comm_size(COMM))
function make_plane(g, speed::T, fixed::T) where {T}
    n = g.n
    cells = CartesianIndices((n[1], n[3]))
    mine = (RANK+1):RANKS:length(cells)
    mass = T === Float32 ? T(2.0^70) : T(2.0^130)
    species = [ParticleSet{3,T}(length(mine); q, m = mass) for q in (1, -1, 1, -1)]
    for (p, i) in enumerate(mine)
        for ps in species
            ps.x[1][p], ps.x[3][p] = Tuple(cells[i]) .- 1
        end
        species[1].v[2][p] = speed
        for j = 2:4
            species[j].x[2][p] = T(2 * (j - 1))
            species[j].weight[p] = j > 2 ? fixed : one(T)
        end
    end
    return species
end
function run_case(g, h::T, speed::T, fixed::T, implicit; restart = false, extra = false) where {T}
    RANK == 0 && println("Case ", (; T, h, speed, fixed, implicit))
    species = make_plane(g, speed, fixed)
    mobile = [true, false, extra, false]
    extra && fill!(species[3].v[1], one(T))
    model =
        implicit ? distributed_implicit_empic(g, species; mobile, c = 2) :
        distributed_empic(g, species; mobile, c = 2, grid_dc = :project)
    implicit ? init!(model, species) : init_empic!(model, species)
    try
        implicit ? step!(model, species, h) : step_empic!(model, species, h)
    catch err
        RANK == 0 && println("Rejected ", sprint(showerror, err))
        @test model.step[] == 0
        return false
    end
    f = implicit ? model.fields : model
    N = g.n[2]
    peak = MPI.Allreduce(maximum(abs, parent(f.rho_np1) .- parent(f.rho_n)), max, COMM)
    rate = peak / h
    function current(cell)
        y = cell[2] - 1
        wave = sum(m -> sinpi(2m * y / N) / m, 1:N÷2)
        return T(Float64(speed) / N - Float64(rate) * wave / pi)
    end
    error = MPI.Allreduce(largest_error(current, f.J[2]), max, COMM)
    rawspeed = MPI.Allreduce(maximum(abs, species[1].v[2]; init = zero(T)), max, COMM)
    RANK == 0 && println(
        "Result ",
        (;
            peak,
            rawspeed,
            rate,
            error,
            normalized = error / (eps(T) * rate),
            cont = implicit ? model.last_report.continuity : NaN,
        ),
    )
    if restart
        arrays = (f.E..., f.B..., f.J..., f.rho_n, f.rho_np1)
        expected = map(a -> copy(parent(a)), arrays)
        dir = MPI.bcast(RANK == 0 ? mktempdir() : "", 0, COMM)
        save_mpi_checkpoint(dir, model)
        load_mpi_checkpoint!(model, dir)
        @test all(map((a, b) -> isequal(a, parent(b)), expected, arrays))
        implicit ? step!(model, species, zero(T)) : step_empic!(model, species, zero(T))
        MPI.Barrier(COMM)
    end
    return (rawspeed == speed && peak == h * speed && error <= 64eps(T) * rate)
end
function run_cases(T, restart)
    n = (9, 9, 9)
    g = distributed_fourier_grid(n, T.(n); process_grid = (RANKS, 1))
    h1 = 32floatmin(T)
    h2, speed2 = T === Float32 ? (T(2.0^-60), T(2.0^-80)) : (T(2.0^-500), T(2.0^-560))
    h3, fixed = T === Float32 ? (T(2.0^-100), T(2.0^55)) : (T(2.0^-996), T(2.0^84))
    for implicit in (false, true), extra in (false, true)
        for (h, speed, w) in (
            (h1, T(1e-5), zero(T)),
            (h2, speed2, zero(T)),
            (h3, one(T), fixed),
            (h3, one(T), 2fixed),
            (h3, one(T), 128fixed),
        )
            ok = run_case(g, h, speed, w, implicit; restart, extra)
            RANK == 0 && println("accepted and accurate ", ok, " cross=", extra)
            @test ok
            flush(stdout)
        end
    end
end
println("Source=", pathof(HybridPlasmaPIC), " rank=", RANK, " of ", RANKS, " on Julia ", VERSION)
for T in (Float32, Float64)
    run_cases(T, true)
end
println("Peak=", Sys.maxrss())
