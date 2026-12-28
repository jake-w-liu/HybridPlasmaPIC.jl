# Frozen-ion packet test of the actual oblique OpenHallHybrid rate including both faces,
# the SAT and the production projection. Run from the repository root.
using HybridPlasmaPIC, LinearAlgebra, Test, Random
const HP = HybridPlasmaPIC
const L = (80.0, 4.0)
const U = -3.3
const N = 1.01
const GUIDE = (cosd(65.0), sind(65.0), 0.0)
const SCALE = 0.125

function build(h, eta)
    nx, ny = Int.(L ./ h)
    op = MixedShockOperators((nx + 1, ny), L)
    # Every marker has the same velocity, so there is no species drag. The prescribed
    # moments during this induction subproblem are the charge density and drift.
    ions = ParticleSet{2,Float64}(nx * ny; q = 1.0, m = 1.0)
    for (p, (i, j)) in enumerate(Iterators.product(1:nx, 1:ny))
        ions.x[1][p] = (i - 0.5) * h
        ions.x[2][p] = (j - 0.5) * h
        ions.v[1][p] = U
    end
    weight = N * h * h
    ions.weight .= weight
    assign_global_particle_ids!(ions)
    src = (OpenHallReservoir(1.0, -1.0, 0.0), OpenHallReservoir(N, -U, 0.5; weight))
    st = OpenHallHybrid(
        op,
        HybridModel(PolytropicElectrons(0.25, 1.0, 5 / 3); η = eta),
        [ions],
        [src];
        pressure_force = :enthalpy_gradient,
        rng = Xoshiro(1),
        ion_boundary = (:specular, :absorbing),
        targets = (GUIDE[2:3], GUIDE[2:3]),
        normal_field = GUIDE[1],
        B = map(b -> fill(b, op.n), GUIDE),
        field_rtol = 1e-6,
        max_levels = 12,
        max_births = 10000,
        max_particles = 100000,
        max_draws = 1000000,
    )
    init!(st, [ions])
    @test all(==(N), st.fields.n)
    @test all(u -> isapprox(u, U; rtol = 2eps()), st.fields.ui[1])
    @test all(iszero, st.fields.ui[2]) && all(iszero, st.fields.ui[3])
    return st
end
function packet(st, mode, s, folded)
    op = st.op
    h = op.dx[1]
    k = 2pi * mode / L[2]
    x = op.coordinates[1] .- L[1] / 2
    y = op.coordinates[2]
    # Compact support makes every formula below independent of the endpoint rows.
    a = [abs(r) < 20 ? cospi(r / 40)^8 : 0.0 for r in x]
    if folded
        a[2:2:end] .*= -1
    end
    D(v) = (circshift(v, -1) .- circshift(v, 1)) ./ (2h)
    C(v) = (circshift(v, -1) .+ circshift(v, 1)) ./ 2
    da = D(a)
    sine = sin.(k .* y)
    b = (a * cos.(k .* y)', -da * sine' ./ k, s * a * sine')
    # Use a second solenoidal perturbation at the right face in both evaluations.
    # It exercises the normal-field projection with finite boundary data.
    # A_z is nonzero on the penultimate row only. Its curl has Bx=Jx=0 on the face.
    # The two supports are disjoint and the common response cancels in the difference.
    edge = map(zero, b)
    edge[1][end-1, :] .= h * k * SCALE .* cos.(k .* y)
    edge[2][end-2, :] .= -SCALE .* sine ./ 2
    edge[2][end, :] .= SCALE .* sine
    # Difference is exact in the ideal model as a polynomial in packet amplitude.
    # Re-evaluate the safety gates and the entire magnetic rate on each side.
    function rate(sign)
        B = ntuple(d -> GUIDE[d] .+ edge[d] .+ sign * SCALE .* b[d], 3)
        out = map(similar, B)
        HP._open_hall_rate!(
            st,
            out,
            B,
            st.fields.n,
            st.fields.ui,
            nothing,
            nothing,
            nothing,
            nothing,
        )
        return out
    end
    plus, minus = rate(1), rate(-1)
    change = map((r, t) -> (r .- t) ./ (2SCALE), plus, minus)
    W = sum(v -> sum(abs2, v), b)
    speed = 2 * sum(d -> sum(x .* b[d] .* change[d]), 1:3) / W
    power = 2 * sum(d -> sum(b[d] .* change[d]), 1:3) / W
    # [D,x]=C and [D^3,x]=3CD^2 in the interior. The displacement derivative
    # consists of advection and Hall rotation. Symmetric diffusion has zero first moment.
    w = 2dot(a, a) + dot(da, da) / k^2
    c0, c1 = dot(a, C(a)), dot(da, C(da)) / k^2
    group = (U * (2c0 + c1) + s * (GUIDE[1] / N) * k * (2c0 + 4c1)) / w
    loss = -2 * st.model.η * (k^2 + (2dot(da, da) + dot(D(da), D(da)) / k^2) / w)
    @test W ≈ op.n[2] * w / 2 rtol = 1e-14
    @test speed ≈ group atol = 2e-11 rtol = 0
    @test power ≈ loss atol = 2e-11 rtol = 0
    println((; h, eta = st.model.η, mode, s, folded, speed, group, power, loss))
    return speed, power
end
@testset "Frozen moments on both oblique meshes" begin
    @test Threads.nthreads() == BLAS.get_num_threads() == 1
    for h in (0.5, 0.25), eta in (0.0, 0.01)
        st = build(h, eta)
        for mode in (1, 2, 3), s in (-1, 1)
            v0, p0 = packet(st, mode, s, false)
            v1, p1 = packet(st, mode, s, true)
            @test v0 < 0 < v1
            @test v0 ≈ -v1 atol = 2e-11 rtol = 0
            @test p0 ≈ p1 atol = 2e-11 rtol = 0
        end
    end
end
