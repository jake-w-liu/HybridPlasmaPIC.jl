include("comparison.jl")
@assert NR == 2
include(joinpath(pwd(), "test/support/TestSupport.jl"))
module MPIRegression
using HybridPlasmaPIC, Test, Main.TestSupport
include(joinpath(pwd(), "test/support/pencil_fields.jl"))
include(joinpath(pwd(), "test/support/implicit_em.jl"))
const COMM = MPI.COMM_WORLD
const RANKS = MPI.Comm_size(COMM)
@testset "Physical pencil opposing streams, exact controls, and tied rows $T" for T in
                                                                                  (Float32, Float64)
    layout = (1, 2)
    g = distributed_fourier_grid(DC_CELLS, T.(DC_CELLS); process_grid = layout)
    build(ps; kwargs...) = distributed_implicit_empic(g, ps; kwargs...)
    check_projection_dc(T, build, RANK+1:RANKS:prod(DC_CELLS), (a, x) -> fill_cells!(x, a))
    g2 = distributed_fourier_grid(ROW_CELLS, T.(ROW_CELLS); process_grid = (2, 1))
    f(ps; kwargs...) = distributed_implicit_empic(g2, ps; kwargs...)
    check_tied_rows(T, f, RANK == 0)
end
function snapshot(s)
    f = s.fields
    arrays = (f.E..., f.B..., f.J..., f.Jraw..., f.rho_n, f.rho_np1)
    return contents(
        map(parent, arrays),
        s.owners,
        s.time[],
        s.step[],
        s.last_report,
        s.source_bindings,
        s._population_counts,
    )
end
@testset "Budget, ordinary march and checkpoint after field refinement" begin
    for T in (Float64, Float32)
        make(; kwargs...) = Main.streaming(T, false, 1, 0, 5; max_jv_shrink = 0, kwargs...)
        s, ps = make()
        @test step!(s, ps, T(6)) === s
        a, b = make()
        folder = MPI.bcast(RANK == 0 ? mktempdir(@__DIR__) : "", 0, COMM)
        save_mpi_checkpoint(folder, s)
        load_mpi_checkpoint!(a, folder)
        @test snapshot(s) == snapshot(a)
        @test step!(s, ps, T(1 / 64)) === s
        @test step!(a, b, T(1 / 64)) === a
        @test snapshot(s) == snapshot(a)
        weak, p = make(; max_linear = 1)
        before = snapshot(weak)
        @test_throws "linear_residual" step!(weak, p, T(6))
        @test !weak.busy && snapshot(weak) == before
    end
end
end
