using HybridPlasmaPIC, LinearAlgebra, Test
import CUDA
include(joinpath(@__DIR__, "src/test/device/support/cuda_implicit_yee_em.jl"))
# Centered cardinal splines and their antiderivatives. These use truncated
# powers directly. Neither interval splitting nor the GPU shape routines enter.
function cardinal(x, d, anti)
    y = x + BigFloat(d + 1) / 2
    y <= 0 && return zero(y)
    y >= d + 1 && return anti ? one(y) : zero(y)
    k = d + Int(anti)
    return sum((-1)^j * binomial(d + 1, j) * max(y - j, 0)^k for j = 0:(d+1)) / factorial(k)
end
function means(x, y, n, d)
    first, last = minmax(x, y)
    f = zeros(BigFloat, n)
    shift = d == 2 ? big"0.5" : big"0.0"
    for j = floor(Int, first)-3:ceil(Int, last)+3
        # Integrating the polynomial primitive in the lifted coordinate
        # accounts for every complete and partial periodic turn.
        a, b = x - j - shift, y - j - shift
        w = a == b ? cardinal(a, d, false) : (cardinal(b, d, true) - cardinal(a, d, true)) / (b - a)
        f[mod1(j + 1, n)] += w
    end
    @test abs(sum(f) - 1) < big"1e-60"
    @test minimum(f) >= -big"1e-60"
    f
end
function audit(a, h)
    cfg = a.configuration
    n, dx, c = cfg.n, BigFloat(cfg.dx), BigFloat(cfg.c)
    rel = haskey(cfg, :relativistic_mover)
    gamma(v) = rel ? sqrt(1 + dot(v, v) / c^2) : big"1.0"
    f0, f1 = a.opening.fields, a.fields
    E = map((x, y) -> (BigFloat.(x) + BigFloat.(y)) / 2, f0.E, f1.E)
    B = map((x, y) -> (BigFloat.(x) + BigFloat.(y)) / 2, f0.B, f1.B)
    I = map(x -> BigFloat.(x), a.impulse)
    ref = ntuple(_ -> zeros(BigFloat, n), 3)
    Q =
        haskey(a, :fixed_charge) ? BigFloat.(a.fixed_charge) :
        fill(BigFloat(cfg.background_charge), n)
    Q1 = copy(Q)
    drift = lorentz = particle = path = kin = big"0.0"
    for (p, start) in zip(a.species, a.opening.particles), j in eachindex(p.weight)
        v0, v1 = BigFloat[start[d+1][j] for d = 1:3], BigFloat[p.v[d][j] for d = 1:3]
        g = gamma(v0) + gamma(v1)
        u = (v0 + v1) / g
        w, q = BigFloat(p.weight[j]), BigFloat(p.q)
        x0, x1 = BigFloat(start[1][j]) / dx, BigFloat(p.x[1][j]) / dx
        x1 += n * round((h * u[1] / dx - (x1 - x0)) / n)
        drift = max(drift, abs(dx * (x1 - x0) - h * u[1]))
        S = means(x0, x1, n, 3)
        F = means(x0, x1, n, 2)
        Q .+= q * w / dx .* means(x0, x0, n, 3)
        Q1 .+= q * w / dx .* means(x1, x1, n, 3)
        ref[1] .+= q * w * (x1 - x0) .* F
        for d = 2:3
            ref[d] .+= (h * q * w * u[d] / dx) .* S
        end
        e = [dot(F, E[1]), dot(S, E[2]), dot(S, E[3])]
        b = [only(unique(B[1])), dot(F, B[2]), dot(F, B[3])]
        residual = (v1 - v0) - (h * q / p.m) .* (e + cross(u, b))
        lorentz = max(lorentz, maximum(abs.(residual) ./ max.(1, abs.(v0))))
        kin += w * p.m * (dot(v1, v1) - dot(v0, v0)) / g
        particle += h * q * w * dot(u, e)
        path += q * w * (dx * (x1 - x0) * e[1] + h * (u[2] * e[2] + u[3] * e[3]))
    end
    qerr = max(maximum(abs, Q - f0.rho), maximum(abs, Q1 - f1.rho))
    ierr = maximum(maximum(abs, y - x) for (x, y) in zip(I, ref))
    gauss = maximum(abs, BigFloat.(f1.E[1]) - circshift(BigFloat.(f1.E[1]), 1) - dx .* f1.rho)
    cont = maximum(abs, dx .* (BigFloat.(f1.rho) - f0.rho) + I[1] - circshift(I[1], 1))
    amp = far = field = grid = big"0.0"
    for d = 1:3
        de = BigFloat.(f1.E[d]) - f0.E[d]
        db = BigFloat.(f1.B[d]) - f0.B[d]
        field += dx * (dot(E[d], de) + c^2 * dot(B[d], db))
        grid += dx * dot(E[d], I[d])
        de .+= I[d]
        if d != 1
            sign = d == 2 ? 1 : -1
            de .+= (sign * h * c^2 / dx) .* (B[5-d] - circshift(B[5-d], 1))
            db .-= (sign * h / dx) .* (circshift(E[5-d], -1) - E[5-d])
        end
        amp = max(amp, maximum(abs.(de) ./ max.(1, abs.(f0.E[d]))))
        far = max(far, maximum(abs.(db) ./ max.(1, abs.(f0.B[d]))))
    end
    truth = (kin, particle, path, grid, field)
    werr = maximum(abs, collect(BigFloat.(a.latest.work)) .- collect(truth))
    energy = abs(kin + field)
    @test maximum((drift, ierr, qerr)) < 1e-12
    @test maximum((lorentz, amp, far)) <= BigFloat(cfg.atol) + cfg.rtol
    @test maximum((gauss, cont)) < 1e-11
    @test werr < 1e-11
    @test energy < 1e-8
    return map(Float64, (; drift, ierr, qerr, lorentz, amp, far, gauss, cont, werr, energy))
end
@testset "Independent charged trajectories, Maxwell system and signed work" begin
    for policy in (:short, :multicell, :turns), proper in (false, true)
        mode = proper ? :relativistic : :nonrelativistic
        st = if policy === :turns
            init!(winding_model(; variable = true, proper, nodal = true))
        else
            ps = policy === :short ? signed_case() : fast_case()
            init!(
                coupled(
                    ps;
                    kinematics = mode,
                    variable_dt = true,
                    max_crossings = policy === :short ? 0 : N,
                    response_frequency = 1.0,
                ),
            )
        end
        for h in (H, H / 2, H / 8)
            s = snapshot(step!(st; dt = h))
            err = audit(s, h)
            println((; policy, proper, h, err))
            wrk = cuda_implicit_yee_em_host_diagnostics(st).latest.work
            @test wrk.energy_defect ==
                  wrk.particle_defect +
                  wrk.coordinate_defect +
                  wrk.assembly_defect +
                  wrk.field_defect
        end
        flush(stdout)
    end
end
