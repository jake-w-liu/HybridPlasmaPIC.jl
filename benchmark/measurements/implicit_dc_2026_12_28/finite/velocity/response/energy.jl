# Independent CIC trajectories on three equally spaced planes.
using HybridPlasmaPIC, LinearAlgebra, Test, FFTW
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads()
function smooth(W, middle, h)
    weight = BigFloat[W, middle, W]
    mass = BigFloat(4096) * W
    u = BigFloat[1, 1, -1]
    prev(x) = circshift(x, 1)
    nxt(x) = circshift(x, -1)
    k = 2big(pi) / 3
    d = zeros(BigFloat, 3)
    for _ = 1:100
        rho = h * (weight .* d - nxt(weight .* d))
        drift = weight .* (u + d)
        mean = sum(drift) / 3
        E = (-h * mean) .- (nxt(rho) - prev(rho)) / (sqrt(big(3)) * k)
        a = h * d / 2
        mid = ((1 .+ a) .* E - a .* prev(E)) / 2
        kick = h * mid / (2mass)
        if maximum(abs, kick - d) < big"1e-65"
            @test all(x -> -1 < h * x < 0, d)
            @test maximum(abs, (nxt(E) - prev(E)) * k / sqrt(big(3)) - rho) < big"1e-60"
            v = u + 2d
            current = (1 .+ a) .* drift - nxt(a .* drift)
            energy = mass * sum(weight .* (v .^ 2 - u .^ 2)) / 6
            work = h * sum(current .* E) / 6
            @test abs(energy - work) < big"1e-48"
            return Float64(energy), Float64.(2d)
        end
        d = kick
    end
    error("unresolved three-plane fixed point")
end

function solve(T, n, W, middle, h)
    cells = CartesianIndices(n)
    mass = T(4096) * W
    ps = [ParticleSet{3,T}(length(cells); q, m = mass) for q in (1, -1)]
    for (i, cell) in enumerate(cells)
        plane = mod1(cell[3] + 1, 3)
        for p in ps
            p.id[i] = i
            p.weight[i] = plane == 2 ? middle : W
            for k = 1:3
                p.x[k][i] = cell[k] - 1
            end
        end
        ps[1].v[3][i] = plane == 3 ? -1 : 1
    end
    opening = copy(ps[1].v[3])
    st = ImplicitEMPICStepper(
        FourierGrid(n, T.(n)),
        CIC(),
        ps;
        mobile = [true, false],
        c = 2,
        reduce_turns = true,
        nonlinear_rtol = 0,
        nonlinear_atol = 128eps(T),
        max_jv_shrink = 0,
    )
    init!(st, ps)
    try
        step!(st, ps, T(h))
    catch err
        err isa ImplicitEMConvergenceError || rethrow()
        @test st.step[] == 0 && !st.busy
        println((; T, n, W, middle, h, err.reason))
        return
    end
    r = implicit_em_diagnostics(st).last_report
    @test r.energy_change == sum(r.defects)
    @test max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <=
          r.tolerance ==
          128eps(T)
    @test max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps(T)
    exact = Rational{BigInt}
    kinetic = sum(eachindex(opening)) do i
        delta = sum(v -> exact(v[i])^2, ps[1].v) - exact(opening[i])^2
        exact(ps[1].weight[i]) * exact(mass) * delta / 2
    end
    @test kinetic == r.delta_kinetic
    forces = extrema(st.fields.E[3])
    dv = extrema((ps[1].v[3] .- opening) ./ eps(Float32))
    values =
        Float64.(
            (r.delta_kinetic, r.particle_work, r.raw_work, r.current_work, r.delta_field) ./
            length(cells)
        )
    println((;
        T,
        n,
        W,
        middle,
        h,
        forces,
        dv,
        values,
        velocity = r.velocity_residual / eps(T),
        linear = r.linear_iterations,
    ))
end
@testset "Independent energy and streaming response" begin
    for (side, W, middle, h) in ((3, 4096, 1, 6), (7, 8192, 2, 12), (7, 8192, 1, 12))
        energy, dv = smooth(W, middle, h)
        println((;
            W,
            middle,
            h,
            energy,
            dv = dv ./ eps(Float32),
            one_epsilon = Float64(4096W) * W * eps(Float32) / 3,
        ))
        for T in (Float32, Float64)
            solve(T, (side, side, 3), W, middle, h)
        end
    end
end
