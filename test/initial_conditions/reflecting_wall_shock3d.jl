# Diagnostics and driver of the shock model with three dimensions. One step of the model is
# tested in reflecting_wall_shock.jl.
using HybridPlasmaPIC, Test, Main.TestSupport

const H = HybridPlasmaPIC

@testset "The divergence uses all three directions" begin
    sh = PerpShock3D(4, 5, 6, 3.0, 2.0, 1.0)
    x, y, z = sh.x, 2pi .* sh.y ./ 2, 2pi .* sh.z
    for i = 1:4, j = 1:5, k = 1:6
        sh.B[1][i, j, k] = 3x[i] + sin(y[j])
        sh.B[2][i, j, k] = x[i] * cos(y[j]) + sin(z[k])
        sh.B[3][i, j, k] = sin(z[k]) * cos(y[j])
    end
    exact = [3 - pi * x[i] * sin(y[j]) + 2pi * cos(z[k]) * cos(y[j]) for i = 1:4, j = 1:5, k = 1:6]
    @test magnetic_divergence3d(sh) ≈ exact rtol = 1e-13
end

# Compressed field up to the node `front(j, k) - 1` with its maximum at the third node.
function front!(sh, front; high = 3)
    for I in CartesianIndices(sh.B[3])
        i, j, k = Tuple(I)
        sh.B[3][I] = i < front(j, k) ? (i == 3 ? high : high - 0.5) : 1
        sh.n[I] = i < front(j, k) ? 2 : 0.5
    end
    return sh
end

@testset "The front is the first node below the middle of the ramp" begin
    sh = front!(PerpShock3D(9, 2, 3, 8.0, 1.0, 1.0), (j, k) -> 4 + j + k)
    positions, center, spread = shock_surface3d(sh)
    @test positions == [5 6 7; 6 7 8]
    @test center == 6.5
    @test spread ≈ sqrt((2.25 + 0.25 + 0.25 + 0.25 + 0.25 + 2.25) / 6)
    # Without a drop the front is at the inflow.
    fill!(sh.B[3], 2)
    @test shock_surface3d(sh)[2:3] == (8, 0)
end

@testset "The compression is averaged between the wall and the front" begin
    # Nodes 5 to 7 lie behind x = 3 and before the front at the node 8.
    sh = front!(PerpShock3D(12, 1, 2, 11.0, 1.0, 1.0; B0 = 2), (j, k) -> 8; high = 6)
    result = H._shock3d_diag(sh)
    @test result == (n2 = 2.0, Bz2 = 5.5, frozen_ratio = 1.375, xf = 7.0)
end

@testset "A disturbance of the initial field has no divergence" begin
    options = (MA = 2, nx = 4, ny = 7, nz = 8, Lx = 3, Ly = 2, Lz = 5, nppc = 1)
    calm, _ = H._load_shock3d(; options...)
    sh, ps = H._load_shock3d(; db_turb = 0.1, options...)
    @test all(isone, calm.B[3])
    @test maximum(abs, magnetic_divergence3d(sh)) < 1e-13
    # Three waves of the amplitude 0.1/sqrt(3) in both transverse components.
    for change in (sh.B[2], sh.B[3] .- 1)
        @test sum(abs2, change) / length(change) ≈ 0.1^2 / 2
    end
    @test sum(ps.weight) ≈ 3 * 2 * 5
    @test sh.τ == 2
end

@testset "The driver finds a compressive shock with a frozen field" begin
    options = (MA = 4, nx = 24, ny = 4, nz = 4, Lx = 30, Ly = 5, Lz = 5, dt = 0.04)
    run(; change...) = run_perp_shock3d(; nppc = 6, nsteps = 100, options..., change...)
    explicit = run()
    @test 1.5 < explicit.n2 < 4
    @test explicit.frozen_ratio ≈ 1 rtol = 0.15
    @test explicit.Vs ≈ 4 / (explicit.n2 - 1)
    @test explicit.M_real ≈ 4 + explicit.Vs
    pressure = 0.35^2 + 0.125
    upstream = MHDState(1.0, explicit.M_real, 0.0, pressure, 0.0, 1.0)
    @test explicit.X_rh ≈ rankine_hugoniot(upstream, 5 / 3).X
    @test (explicit.mean_xs, explicit.sigma_xs) == shock_surface3d(explicit.sh)[2:3]
    @test explicit.maxdivB == maximum(abs, magnetic_divergence3d(explicit.sh))
    implicit = run(; field_method = :cn)
    @test implicit.n2 ≈ explicit.n2 rtol = 0.02
    # Without a step nothing is compressed, and the speed of the shock is unknown.
    start = run(; nsteps = 0, nppc = 1)
    @test map(isnan, (start.Vs, start.M_real, start.X_rh)) == ntuple(_ -> start.n2 <= 1, 3)
    check_inputs(
        "nx must be at least 3" => () -> run(; nx = 2),
        "ny must be positive" => () -> run(; ny = 0),
        "nz must be positive" => () -> run(; nz = 0),
        "nppc must be positive" => () -> run(; nppc = 0),
        "nsteps must be non-negative" => () -> run(; nsteps = -1),
        "MA must be finite and positive" => () -> run(; MA = 0),
        "Lx must be finite and positive" => () -> run(; Lx = 0),
        "Ly must be finite and positive" => () -> run(; Ly = 0),
        "Lz must be finite and positive" => () -> run(; Lz = 0),
        "vthi must be finite and non-negative" => () -> run(; vthi = -1),
        "db_turb must be finite and non-negative" => () -> run(; db_turb = -1),
    )
end
