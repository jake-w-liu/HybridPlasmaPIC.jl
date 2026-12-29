using HybridPlasmaPIC, Test, MPI, PencilFFTs, PencilArrays, LinearAlgebra
ensure_mpi_initialized!()
ENV["PMI_RANK"] = string(mpi_comm_rank())
include(joinpath(pwd(), "test", "support", "TestSupport.jl"))
using Main.TestSupport
include(joinpath(pwd(), "test", "support", "pencil_fields.jl"))
const COMM = MPI.COMM_WORLD
@assert startswith(pathof(HybridPlasmaPIC), pwd()) &&
        VERSION >= v"1.13" &&
        BLAS.get_num_threads() == 1
function say(args...)
    RANK == 0 && println(args...)
    flush(stdout)
end
function clocks(T)
    n = (5, 5, 5)
    ps = ParticleSet{3,T}[]
    grid = distributed_fourier_grid(n, T.(n); process_grid = (1, 2))
    create(cycles) = distributed_implicit_empic(grid, ps; n_sub = cycles)
    bad = create(typemax(Int))
    init!(bad, ps)
    @test_throws "clock cannot reach" step!(bad, ps, one(T))
    @test iszero(bad.step[]) && !bad.busy && iszero(bad.time[])
    for count in (2, 3, 5, 7)
        st = create(count)
        init!(st, ps)
        limit = 2count * floatmin(T)
        @test_throws "resolve each substep half interval" step!(st, ps, prevfloat(BigFloat(limit)))
        @test_throws "resolve each substep half interval" step!(st, ps, prevfloat(limit))
        @test step!(st, ps, limit) === st
        @test st.time[] == limit && st.last_report.dt == 2floatmin(T) && st.last_dt[] == limit
        @test step!(st, ps, 0) === st
        clock = limit
        for (j, h) in enumerate(T[0.7, 0.1, 1.0, 2.0, 0.6])
            fast = h / count
            for _ = 1:count
                clock += fast
            end
            step!(st, ps, h)
            @test st.time[] == clock && st.step[] == j + 1
            @test st.last_dt[] == h && st.last_report.dt == fast
            @test implicit_em_diagnostics(st).current_time_offset == -fast / 2
        end
        save = MPI.bcast(RANK == 0 ? mktempdir() : "", 0, COMM)
        path = save_mpi_checkpoint(save, st)
        restored = create(count)
        load_mpi_checkpoint!(restored, save)
        @test restored.time[] == clock && restored.step[] == st.step[]
        @test restored.last_dt[] == st.last_dt[] && restored.last_report.dt == st.last_report.dt
        MPI.Barrier(COMM)
        say((; T, count, clock))
    end
end
function cost()
    n = (5, 5, 5)
    grid = distributed_fourier_grid(n, Float64.(n); process_grid = (2, 1))
    function prepare(cycles)
        ps = [ParticleSet{3,Float64}(RANK == 0 ? prod(n) : 0; q, m = 1) for q in (-1, 1)]
        cell = CartesianIndices(n)
        for s = 1:2, p in eachindex(ps[s].id)
            for d = 1:3
                ps[s].x[d][p] = cell[p][d] - 1 + (s == 1 && d == 2 ? 0.25 : 0)
            end
            ps[s].weight[p] = 1
            ps[s].id[p] = p
        end
        st = distributed_implicit_empic(
            grid,
            ps;
            c = 2,
            n_sub = cycles,
            mobile = [true, false],
            nonlinear_atol = 1e-10,
            nonlinear_rtol = 0,
        )
        fill_cells!(c -> cospi(2c[2] / 5) / 8, st.fields.E[3])
        fill_cells!(c -> sinpi(2c[2] / 5) / 8, st.fields.E[1])
        init!(st, ps)
    end
    function take_time(st)
        MPI.Barrier(COMM)
        stats = @timed for i = 1:(3÷st.n_sub)
            step!(st, st.owners, st.n_sub / 16)
        end
        ms = MPI.Allreduce(stats.time * 1000, max, COMM)
        bytes = MPI.Allreduce(stats.bytes, max, COMM)
        ms, bytes
    end
    left, right = prepare(1), prepare(3)
    function state(s)
        f = s.fields
        contents(
            map(parent, (f.E..., f.B..., f.J..., f.Jraw..., f.rho_n, f.rho_np1)),
            s.owners,
            s.time[],
            s.source_bindings,
        )
    end
    for i = 1:11
        for st in (isodd(i) ? (left, right) : (right, left))
            ms, bytes = take_time(st)
            say((; cycles = st.n_sub, i, ms, bytes, rss = Sys.maxrss()))
        end
        @test isequal(state(left), state(right))
        @test left.step[] == 3right.step[]
        @test left.last_report.delta_field == right.last_report.delta_field
    end
end
@testset "Boundary and cost" begin
    clocks(Float32)
    clocks(Float64)
    cost()
end
