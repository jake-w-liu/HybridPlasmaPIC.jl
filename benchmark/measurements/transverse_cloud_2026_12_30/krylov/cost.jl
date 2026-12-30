# Run in separate Julia >= 1.13 processes on the baseline and candidate.
# Optional arguments: logical base mesh width (default 8) and odd warm trial count.
# All comparisons use one BLAS thread and the same fixed charged state.
using HybridPlasmaPIC, LinearAlgebra, Test
VERSION >= v"1.13" || error("Use Julia 1.13 or newer")
BLAS.set_num_threads(1)
const H = HybridPlasmaPIC
function setup(n)
    refined = [(0, (i, j)) for i = (n÷2+1):n for j = 1:n]
    mesh = CartesianAMRHierarchy((n, n), (1.0, 1.0), refined; periodic = true)
    plus = ParticleSet{2,Float64}(1; m = 1.0, q = 1.0)
    minus = ParticleSet{2,Float64}(1; m = 2.0, q = -1.0)
    species = [plus, minus]
    for (ps, x, y, vx, vy) in
        ((plus, 15 / 16, 5 / 16, 3 / 4, 1 / 2), (minus, 1 / 4, 5 / 8, -1 / 4, -1 / 8))
        ps.x[1][1], ps.x[2][1], ps.v[1][1], ps.v[2][1] = x, y, vx, vy
        ps.weight[1] = 1.0
    end
    clouds = (YeeTriangularCloud(3 / 8), YeeTriangularCloud(1 / 2))
    st = AdaptiveCompositeElectrostaticPIC(mesh, species; clouds, rtol = 1e-12)
    return init!(st, species), species
end
function measured(f, label, count)
    times, bytes = Float64[], Int[]
    for trial = 0:count
        result = @timed f()
        if trial > 0
            push!(times, result.time)
            push!(bytes, result.bytes)
        end
        println((;
            trial,
            label,
            seconds = result.time,
            bytes = result.bytes,
            compile = result.compile_time,
        ))
    end
    mid = (count + 1) ÷ 2
    stats = (
        stage = label,
        ms = sort(times)[mid] * 1000,
        alloc_B = sort(bytes)[mid],
        peak_B = Sys.maxrss(),
    )
    @show stats
    return stats
end
function benchmark(n, count)
    @assert n >= 4 && iseven(n) && count >= 1 && isodd(count)
    @show VERSION pathof(HybridPlasmaPIC) Sys.CPU_NAME Threads.nthreads() BLAS.get_num_threads() BLAS.get_config()
    st, species = setup(n)
    step!(st, species, 1 / 64)
    model = st._state
    source = H._ace_source(st, model.mesh, model.species)
    @show n length(st.mesh.addresses) length(st.phi) model.solve_report.iterations model.solve_report.max_residual
    @test model.solve_report.iterations > 0
    replay =
        () -> H._ace_material_check_original_solve(
            st,
            model.operator,
            model.phi,
            model.solve_report,
            source,
        )
    reference = measured(replay, :one_cold_replay, count)
    snapshot = measured(() -> H._checkpoint_state(st, species), :snapshot, count)
    mktempdir(@__DIR__) do folder
        path = joinpath(folder, "active-count.jls")
        saved = measured(() -> save_checkpoint(path, st, species), :save, count)
        dest, others = setup(n)
        restored = measured(() -> load_checkpoint!(dest, others, path), :load, count)
        @test isequal(st.phi, dest.phi) && st.step == dest.step
        @test all(i -> isequal(species[i].v, others[i].v), eachindex(others))
        println((; n, reference, snapshot, saved, restored))
    end
end
benchmark(isempty(ARGS) ? 8 : parse(Int, ARGS[1]), length(ARGS) < 2 ? 7 : parse(Int, ARGS[2]))
