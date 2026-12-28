using HybridPlasmaPIC, Statistics, Test, LinearAlgebra
import CUDA

@assert VERSION >= v"1.13" && CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
include(joinpath(pkgdir(HybridPlasmaPIC), "benchmark/support/cuda_calls.jl"))
const QUIET = 4096
const SIDE = 8.0
const WAVE = 2π / SIDE

function load_species(n::NTuple{D}, T, amplitude, sign) where {D}
    transverse = CartesianIndices(Base.tail(n))
    nx = div(QUIET, length(transverse))
    ps = ParticleSet{D,T}(QUIET; q = T(sign), m = one(T))
    fill!(ps.weight, T(SIDE * length(transverse) / QUIET))
    for (l, cell) in enumerate(transverse), i = 1:nx
        p = (l - 1) * nx + i
        ps.id[p] = UInt64(p + (sign > 0 ? QUIET : 0))
        ps.x[1][p] = T(SIDE * (i - 0.5) / nx)
        for j = 2:D
            ps.x[j][p] = T(cell[j-1] - 0.5)
        end
        ps.v[1][p] = T(sign * amplitude * cospi((2i - 1) / nx) / 2)
    end
    return device(ps)
end

function amplitude(x, field, scale)
    return 2sum(i -> field[i] * cispi(2x[i] / SIDE), eachindex(x)) / scale
end

function sample(T, n, law, steps, capacity, seed, a)
    V = SIDE * prod(Base.tail(n))
    L = (T(SIDE), map(T, Base.tail(n))...)
    ps = [load_species(n, T, a, q) for q in (-1, 1)]
    common = (; capacity, seed, weight = V / capacity)
    src =
        law === :supply ? (; pair_supply = (; common..., rate = capacity)) :
        (; photoionization = (; common..., hazard = 2, photon_energy = 1, binding_energy = 1))
    st = init!(cuda_electrostatic_stepper(n, L, ps; shape = TSC(), dt = 1 / steps, src...))
    for j = 1:steps
        step!(st)
    end
    s = cuda_electrostatic_host_snapshot(st)
    phase = law === :supply ? s.pair_source : s.photo_source.phase
    @test s.step == steps && s.time == 1
    @test 0 < phase.last_born <= phase.born <= capacity
    @test law !== :supply || phase.born == capacity
    @test all(row -> length(row.id) == QUIET + phase.born, s.species)
    @test all(
        row -> all(v -> all(iszero, view(v, length(v)-phase.last_born+1:length(v))), row.v),
        s.species,
    )
    grid = collect(0:n[1]-1) .* (SIDE / n[1])
    project(field) =
        amplitude(grid, vec(mean(reshape(Float64.(field), n[1], :); dims = 2)), n[1] * a)
    E, rho = project(s.fields.E[1]), project(s.fields.rho)
    charge = mean(Float64, s.fields.rho)
    defect = abs(E - im * rho / WAVE)
    @test abs(charge) < 2e-5
    @test defect < 2e-5
    J = 0.0
    born = 0.0
    for row in s.species
        term(i) = row.q * Float64(row.weight[i]) * row.v[1][i] * cospi(2Float64(row.x[1][i]) / SIDE)
        J += 2sum(term, eachindex(row.id)) / (V * a)
        born += 2sum(term, QUIET+1:length(row.id)) / (V * a)
    end
    @test all(isfinite, (real(E), imag(E), J, born))
    return (phase.born, real(E), imag(E), J, born, charge, defect)
end

function trial(io, T, D, law, seed, name, nx, k, capacity, a)
    n = (nx, ntuple(_ -> 4, D - 1)...)
    obs = @timed sample(T, n, law, k, capacity, seed, a)
    println(
        io,
        join(
            (
                T,
                D,
                law,
                seed,
                name,
                nx,
                k,
                capacity,
                a,
                obs.value...,
                obs.time,
                obs.bytes,
                CUDA.used_memory(),
                Sys.maxrss(),
            ),
            '\t',
        ),
    )
    flush(io)
end

function run_study(output, T, D)
    println((;
        VERSION,
        cuda = pkgversion(CUDA),
        gpu = CUDA.name(CUDA.device()),
        T,
        D,
        threads = Threads.nthreads(),
        blas = BLAS.get_num_threads(),
    ))
    ispath(output) && error("select a fresh results path")
    open(output, "w") do io
        println(
            io,
            join(
                split(
                    "T D source seed study n steps capacity amplitude events E Esin J born charge defect seconds allocated gpu_live rss",
                ),
                '\t',
            ),
        )
        @testset "Cold wave with growing source" begin
            for law in (:supply, :photo)
                for seed = 7101:7108
                    for k in (4, 8, 16, 32)
                        trial(io, T, D, law, seed, :time, 32, k, 16384, 1 / 64)
                    end
                    for nx in (4, 8, 16, 32)
                        trial(io, T, D, law, seed, :mesh, nx, 16, 16384, 1 / 64)
                    end
                    GC.gc(false)
                end
                println((; law, phase = "time and mesh", rss = Sys.maxrss()))
                flush(stdout)
                for seed = 7201:7232
                    for c in (1024, 4096, 16384)
                        trial(io, T, D, law, seed, :noise, 16, 8, c, 1 / 64)
                    end
                    seed % 4 == 0 && GC.gc(false)
                end
                for seed = 7301:7308
                    trial(io, T, D, law, seed, :holdout, 16, 16, 16384, 1 / 32)
                end
                println((; law, phase = "complete", rss = Sys.maxrss()))
                GC.gc(true)
                flush(stdout)
            end
        end
    end
end
@assert length(ARGS) == 2 && first(ARGS) in ("2", "3")
run_study(last(ARGS), first(ARGS) == "2" ? Float32 : Float64, parse(Int, first(ARGS)))
