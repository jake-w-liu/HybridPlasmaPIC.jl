# Crank-Nicolson steps of the magnetic field in the shock model with three dimensions.
using HybridPlasmaPIC, LinearAlgebra, Random, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

include("support/shocks.jl")

const H = HybridPlasmaPIC
const PARAMETERS = (Te = 0.3, γe = 1.5, η = 0.1, τ = 0.7, B0 = 1.2, nfloor = 0.9)
const LENGTHS = (2.0, 3.0, 1.7)

function ready(T = Float64, sizes = (3, 5, 2); count = 40, options...)
    sh = disturb!(shock(T, sizes, LENGTHS; PARAMETERS..., options...); seed = 3)
    ps = ions(T, LENGTHS, count; seed = 4)
    start!(sh, ps)
    return sh, ps
end
implicit!(sh, ps, dt = 0.1; options...) = step_shock3d!(sh, ps, dt; field_method = :cn, options...)

# Odd and even numbers of cells, and a grid without transverse derivatives.
const GRIDS = ((Float64, (4, 4, 3)), (Float32, (3, 3, 2)), (Float64, (3, 1, 1)))

@testset "One step on $sizes cells in $T" for (T, sizes) in GRIDS
    g = grid(sizes, LENGTHS)
    sh, ps = ready(T, sizes)
    before = state(g, sh)
    rows = kept(g, moved(g, ps, before, 0.25))
    @test implicit!(sh, ps, 0.25; NB = 2) === sh
    check_particles(ps, rows)
    # The solver stops at a residual of 100eps(T) times the norm of the right side.
    expected = advanced(g, ps, before.B, nothing, PARAMETERS, 0.25, 2; solve = trapezoid)
    check_state(g, sh, expected; tolerance = 10_000eps(T))
end

@testset "A field in equilibrium stays exactly" begin
    sh, ps = shock(Float64, (4, 3, 2), LENGTHS), ParticleSet{3,Float64}(0)
    implicit!(sh, ps, 10)
    @test all(a -> all(iszero, a), sh.B[1:2])
    @test all(isone, sh.B[3])
end

@testset "A workspace serves other parameters, periods and numbers of ions" begin
    sh, ps = ready()
    workspace = ShockCNWorkspace(sh, ps; memory = 3)
    implicit!(sh, ps; cn_workspace = workspace)
    sh.η, sh.Ly, sh.Lz, sh.dy, sh.dz = 0.2, 2.5, 1.9, 0.5, 0.95
    append_particles!(ps, ions(Float64, (2.0, 2.5, 1.9), 15; seed = 5))
    # A copy has plans of its own and works after the original is gone.
    copied, workspace = deepcopy(workspace), nothing
    GC.gc()
    expected = deepcopy((sh, ps))
    implicit!(expected...; cn_workspace = ShockCNWorkspace(expected...; memory = 3))
    implicit!(sh, ps; cn_workspace = copied)
    @test isempty(differences(contents(sh, ps), contents(expected...)))
    # The operator uses the stored spectrum and plans.
    large = ShockCNWorkspace(shock(Float64, (3, 16, 16), LENGTHS))
    A = H._ShockCNOperator(large.trial, 0.1, large.fourier)
    out, x = zeros(first(size(A))), rand(first(size(A)))
    @test allocations(mul!, out, A, x) < sizeof(large.fourier.spectrum)
end

# `change!` prepares a failure at a different place of the step.
function check_failure(change!, message; dt = 0.1, count = 40, options...)
    sh, ps = ready(; count)
    change!(sh, ps)
    old = contents(sh, ps)
    @test_throws message implicit!(sh, ps, dt; options...)
    @test isempty(differences(contents(sh, ps), old))
end

@testset "A failed step leaves the shock and its ions as they were" begin
    none(sh, ps) = nothing
    check_failure(none, "shock CN solve failed after 1 iterations: residual"; cn_maxiter = 1)
    # Nonzero at the input precision, zero at the Float64 grid precision.
    tiny = big"1e-400"
    check_failure(none, "nonzero dt must survive conversion"; dt = tiny)
    check_failure(none, "CN tolerances must survive conversion"; cn_atol = tiny)
    check_failure(none, "CN tolerances must survive conversion"; cn_rtol = tiny, cn_atol = 1)
    check_failure("nonfinite trial particle advance"; dt = 10) do _, ps
        fill!(ps.v[1], floatmax() / 2)
    end
    # Each value is finite, but the norm of the field is not.
    check_failure("after 0 iterations: residual Inf"; count = 0, dt = 0) do sh, _
        foreach(b -> fill!(b, floatmax() / 2), sh.B)
    end
    # The first substep triples the value at the inflow, and the second one overflows.
    check_failure(ShockCNConvergenceError; count = 0, dt = 5) do sh, _
        sh.τ, sh.η, sh.B0 = -0.2, 0, 0
        foreach(b -> fill!(b, 0), sh.B)
        sh.B[3][3, :, :] .= floatmax() / 8
    end
    # The field has been advanced when the electron pressure overflows.
    check_failure("nonfinite final shock state") do sh, ps
        sh.Te = floatmax()
        ps.weight .*= 100
    end
end

@testset "The CN trial cannot write through to the caller" begin
    sh, ps = ready()
    ws = ShockCNWorkspace(sh, ps)
    # Each of these choices used to push or deposit on the caller before GMRES failed.
    for (state, particles) in ((ws.trial, ps), (sh, ws.particles))
        before = contents(state, particles)
        @test_throws "arrays must be independent" implicit!(
            state,
            particles;
            cn_workspace = ws,
            cn_maxiter = 1,
        )
        @test isempty(differences(contents(state, particles), before))
    end
    # Sharing even a single array with otherwise independent scratch is unsafe.
    before = contents(sh, ps)
    ws.trial.mx = sh.B[1]
    @test_throws "arrays must be independent" implicit!(sh, ps; cn_workspace = ws)
    ws.trial.mx = similar(sh.n)
    ws.particles.weight = ps.weight
    @test_throws "arrays must be independent" implicit!(sh, ps; cn_workspace = ws)
    @test isempty(differences(contents(sh, ps), before))
end

@testset "Invalid options and storage are rejected" begin
    sh, ps = ready(; count = 2)
    step(ps = ps; options...) = () -> implicit!(sh, ps; options...)
    explicit(; options...) = () -> step_shock3d!(sh, ps, 0.1; options...)
    small = shock(Float64, (3, 1, 1), LENGTHS)
    narrow = shock(Float32, (3, 5, 2), LENGTHS)
    function damaged(change!)
        ws = ShockCNWorkspace(sh, ps)
        change!(ws)
        return step(; cn_workspace = ws)
    end
    shared = ions(Float64, LENGTHS, 2; seed = 1)
    shared = ParticleSet{3,Float64}(
        (shared.x[1], shared.x[1], shared.x[3]),
        shared.v,
        shared.weight,
        shared.id,
        shared.tag,
        1,
        1,
    )
    old = contents(sh, ps)
    check_inputs(
        "field_method must be :rk4 or :cn" => explicit(; field_method = :euler),
        "CN options require field_method=:cn" => explicit(; cn_maxiter = 3),
        "CN options require field_method=:cn" => explicit(; cn_atol = 1),
        "CN options require field_method=:cn" => explicit(; cn_rtol = 1e-3),
        "CN options require" => explicit(; cn_workspace = ShockCNWorkspace(sh, ps)),
        "cn_rtol must be finite and non-negative" => step(; cn_rtol = -1),
        "cn_atol must be finite and non-negative" => step(; cn_atol = -1),
        "cn_rtol must be below one" => step(; cn_rtol = 1),
        "at least one CN tolerance must be positive" => step(; cn_rtol = 0),
        "cn_maxiter must be a positive integer" => step(; cn_maxiter = 0),
        "CN memory must be a positive integer" => () -> ShockCNWorkspace(sh, ps; memory = 0),
        "same precision as the shock" => step(; cn_workspace = ShockCNWorkspace(narrow)),
        "CN workspace grid dimensions differ" => step(; cn_workspace = ShockCNWorkspace(small)),
        "CN workspace grid dimensions differ" => damaged(ws -> push!(ws.fourier.ky, 0)),
        "CN workspace grid dimensions differ" => damaged(ws -> push!(ws.trial.x, 0)),
        "CN GMRES workspace dimensions differ" => damaged(ws -> push!(ws.solver.c, 0)),
        "CN solver vector lengths differ" => damaged(ws -> push!(ws.solver.V[1], 0)),
        "CN solver vector lengths differ" => damaged(ws -> push!(ws.rhs, 0)),
        "arrays must be independent" => damaged(ws -> ws.solver.V[1] = ws.guess),
        "CN requires ordinary CPU Vector particle storage" => step(viewed(ps)),
        "must not share backing storage" => step(shared),
    )
    @test isempty(differences(contents(sh, ps), old))
end
