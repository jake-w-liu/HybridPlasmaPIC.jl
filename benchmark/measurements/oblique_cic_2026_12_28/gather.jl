# Diagnostic circulation of the frozen pressure force on Case 42/46 grids.
using HybridPlasmaPIC, LinearAlgebra, Test, SHA
const HP = HybridPlasmaPIC
include(joinpath(pkgdir(HP), "validation", "42_preisser2020_oblique_shock", "shock.jl"))
rms(a) = sqrt(sum(abs2, a) / length(a))

# On each edge, CIC is linear in distance, so the midpoint rule is exact.
# Use the same gather as the particle update, including the periodic seam.
function circulation(st, E; trim = 4)
    nx, ny = st.op.n
    d = st.op.dx[1]
    ps = ParticleSet{2,Float64}(2 * nx * ny; q = 1.0, m = 1.0)
    k(i, j) = i + nx * (j - 1)
    for j = 1:ny, i = 1:nx
        p = k(i, j)
        ps.x[1][p] = min(i - 0.5, nx - 1) * d
        ps.x[2][p] = (j - 1) * d
        ps.x[1][p+nx*ny] = (i - 1) * d
        ps.x[2][p+nx*ny] = (j - 0.5) * d
    end
    HP._open_hall_gather!(st, ps, (; E, B = st.fields.B))
    ex = reshape(view(st.work.Ep[1], 1:nx*ny), nx, ny)
    ey = reshape(view(st.work.Ep[2], (nx*ny+1):(2*nx*ny)), nx, ny)
    return [
        d * (ex[i, j] + ey[i+1, j] - ex[i, mod1(j + 1, ny)] - ey[i, j]) for
        i = (1+trim):(nx-1-trim), j = 1:ny
    ]
end

# Charge-weighted ion force per unit volume in the periodic direction.
function force_density(st, species, E)
    force = 0.0
    for ps in species
        HP._open_hall_gather!(st, ps, (; E, B = st.fields.B))
        force += sum(p -> ps.q * ps.weight[p] * st.work.Ep[2][p], eachindex(ps.weight))
    end
    return force / prod(st.op.L)
end

function isolated(st, n, policy)
    rate, ui = map(zero, st.fields.B), map(zero, st.fields.ui)
    w = MixedHallWorkspace(st.op; pressure_force = policy)
    result = mixed_hall_rhs!(rate, st.fields.B, n, ui, st.model, st.op, w)
    @test all(a -> all(iszero, a), result.J)
    @test all(iszero, result.E[3])
    return result.E, rate[3]
end

function wave(st, k, l)
    x, y = st.op.coordinates
    d = st.op.dx[1]
    a = 1 / 16
    H = [a * cos(k * s + l * t) for s in x, t in y]
    n = @. (1 + 8 * H / 5)^(3 / 2)
    E, bz = isolated(st, n, :enthalpy_gradient)
    @test rms(bz) < 1e-12
    loops = circulation(st, E)
    symbol =
        2 *
        a *
        (d * l * sin(k * d / 2) * cos(l * d / 2) - sin(k * d) * cos(k * d / 2) * sin(l * d / 2))
    exact = [symbol * cos(k * (s + d / 2) + l * (t + d / 2)) for s in x[5:end-5], t in y]
    @test maximum(abs, loops - exact) < 1e-12
    return rms(loops)
end

function measure(io, setting, seed)
    st, species = _oblique_shock_model(setting, seed)
    HP._open_hall_reserve!(st, species)
    _, ny = st.op.n
    d = st.op.dx[1]
    n = st.fields.n
    @test st.shape isa CIC && st.op.dx == (d, d)
    if seed == 1 && setting.protons == 64
        @test wave(st, 0.0, π / (2d)) < 1e-12
        @test wave(st, π / (2d), 0.0) < 1e-12
        @test wave(st, π / (2d), π / (2d)) ≈ (π / 2 - 1) / (16 * sqrt(2)) atol = 1e-12
        @test wave(st, π / d, π / (2d)) ≈ π / 32 atol = 1e-12
    end
    for policy in (:pressure_gradient, :enthalpy_gradient)
        E, bz = isolated(st, n, policy)
        loop = circulation(st, E)
        ai = force_density(st, species, E)
        charge_force = vec(sum(n .* E[2]; dims = 2)) ./ ny
        ag = dot(st.op.sbp.H, charge_force) / st.op.L[1]
        @test abs(ai - ag) < 1e-12
        arow = rms(charge_force[5:end-4])
        b = rms(bz[5:end-4, :])
        if policy === :enthalpy_gradient
            @test b < 1e-12
            @test arow > 1e-8
        else
            @test b > 1e-3
            @test arow < 1e-12
        end
        @test rms(loop) > 1e-3
        row = (
            d,
            setting.protons,
            seed,
            policy,
            b,
            rms(loop),
            rms(loop) / d^2,
            arow,
            ai,
            bytes2hex(sha256(reinterpret(UInt8, vec(n)))),
        )
        println(io, join(row, '\t'))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    @testset "CIC circulation and transverse force on the opening states" begin
        @test VERSION == v"1.13.5"
        @test Threads.nthreads() == BLAS.get_num_threads() == 1
        open(only(ARGS), "w") do io
            println(
                io,
                "cell\tprotons\tseed\tpolicy\tgrid_bz\twork\tcurl\trow_force\tmean_force\tn_sha256",
            )
            for cell in (0.5, 0.25), protons in (64, 20), seed = 1:4
                setting = (; _OBLIQUE_BASE..., cell, protons, helium = protons ÷ 4)
                measure(io, setting, seed)
                GC.gc(true)
            end
        end
    end
end
