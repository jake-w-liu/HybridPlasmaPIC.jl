using HybridPlasmaPIC, Test, MPI, PencilArrays, PencilFFTs, LinearAlgebra, FFTW
@assert VERSION == v"1.13.5" && startswith(pathof(HybridPlasmaPIC), pwd())
@assert Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt) === nothing
BLAS.set_num_threads(1);
FFTW.set_num_threads(1);
ensure_mpi_initialized!()
const COMM = MPI.COMM_WORLD
const RANK = Int(MPI.Comm_rank(COMM))
const RANKS = Int(MPI.Comm_size(COMM))
RANK == 0 && @show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() pkgversion(MPI) RANKS
include("wavecommon.jl")
function staged(s)
    f = s.fields
    deepcopy((
        map(parent, (f.E..., f.B..., f.J..., f.Jraw..., f.rho_n, f.rho_np1)),
        map(p -> (p.x, p.v, p.weight, p.id, p.tag), s.owners),
        s.step[],
        s.time[],
        s.last_dt[],
        ntuple(i -> getfield(s.last_report, i), fieldcount(typeof(s.last_report))),
    ))
end
function rotate(T, shape, sgn, nsub)
    m = mode(T, 3, shape, sgn; transverse = RANKS == 2 ? 3 : 5)
    @assert RANKS in (2, 4, 8)
    grid_shape = RANKS == 8 ? (4, 2) : (RANKS, 1)
    process_grid = sgn > 0 ? grid_shape : reverse(grid_shape)
    grid = distributed_fourier_grid(m.n, m.L; process_grid)
    mine = RANK+1:RANKS:prod(m.n)
    ps = populations(m, mine)
    tol = T === Float64 ? 1e-11 : 64eps(T)
    s = distributed_implicit_empic(
        grid,
        ps;
        shape,
        c = m.c,
        n_sub = nsub,
        component_forcing = true,
        nonlinear_rtol = 0,
        nonlinear_atol = tol,
        memory = 5,
    )
    for (f, seed) in ((s.fields.E, m.E), (s.fields.B, m.B)), l = 1:3
        nodes = PencilArrays.global_view(f[l])
        for I in CartesianIndices(nodes)
            nodes[I] = seed[l][I]
        end
    end
    init!(s, ps)
    θ = t = 0.0
    maxerr = maxen = maxwork = maxtol = 0.0
    path = MPI.bcast(RANK == 0 ? mktempdir() : "", 0, COMM)
    for (step, dt) in enumerate(T[1/4, 3/8, 3/16])
        h = dt / nsub
        θ, θ0 = phase(m, h, nsub, θ)
        step == 3 && save_mpi_checkpoint(path, s)
        step!(s, ps, dt)
        for j = 1:nsub
            t = T(t + h)
        end
        @test s.step[] == step && s.time[] === t
        if step == 3
            continued = staged(s)
            load_mpi_checkpoint!(s, path)
            step!(s, ps, dt)
            @test isequal(continued, staged(s))
        end
        d = implicit_em_diagnostics(s)
        r = d.last_report
        f = s.fields
        @test d.current_time_offset === -h / 2 && r.dt === h
        @test r.energy_change == sum(r.defects) == r.delta_field + r.delta_kinetic
        vv(x) = map(PencilArrays.global_view, x)
        e = errors(
            m,
            vv(f.E),
            vv(f.B),
            vv(f.J),
            vv(f.Jraw),
            PencilArrays.global_view(f.rho_np1),
            s.owners,
            θ,
            θ0,
        )
        maxerr = max(maxerr, MPI.Allreduce(maximum(values(e)[1:7]), max, COMM))
        ene = MPI.Allreduce(e.energy, +, COMM)
        maxen = max(maxen, abs(ene / energy0(m) - 1), abs(Float64(d.total) / energy0(m) - 1))
        maxwork = max(
            maxwork,
            maximum(
                abs,
                Float64.((
                    r.delta_kinetic,
                    r.delta_field,
                    r.particle_work,
                    r.raw_work,
                    r.current_work,
                )),
            ),
        )
        maxtol =
            max(maxtol, maximum((r.velocity_residual, r.electric_residual, r.magnetic_residual)))
    end
    @test maxerr < 32tol
    @test maxen < 32tol
    @test maxwork < 32tol
    @test maxtol <= tol
    if RANK == 0
        println("CPUWAVE ", (; T, shape, sgn, nsub, ω = m.ω, maxerr, maxen, maxwork, maxtol))
        flush(stdout)
    end
end
@testset "Magnetized pair on CPU pencils" begin
    for T in (Float64, Float32),
        (shape, nsub) in ((PCS(), 3), (CIC(), 2), (TSC(), 3)),
        sgn in (-1, 1)

        @testset "T=$T shape=$shape sign=$sgn" begin
            rotate(T, shape, sgn, nsub)
        end
    end
end
@show Sys.maxrss()
