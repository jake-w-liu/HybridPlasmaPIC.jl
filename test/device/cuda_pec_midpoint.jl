# A direct residual calculation from the two stored endpoints. No solver
# coefficients, path routines or current stencils are used in this reference.
using HybridPlasmaPIC, Test, LinearAlgebra, Serialization
import CUDA

CUDA.functional() || error("The PEC midpoint suite requires an NVIDIA GPU")
CUDA.allowscalar(false)
const CONTROL = (atol = 1e-13, rtol = 1e-13, max_iterations = 64)
const H = 0.125
const DX = 0.5
const C = 2.5

function population(q, m, x, v, weight)
    ps = ParticleSet{1,Float64}(length(x); q, m)
    ps.x[1] .= x
    for d = 1:3
        ps.v[d] .= v[d]
    end
    ps.weight .= weight
    dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
    return ParticleSet{1,Float64}(
        map(dev, ps.x),
        map(dev, ps.v),
        dev(ps.weight),
        dev(ps.id),
        dev(ps.tag),
        q,
        m,
    )
end

function example(rel; subcycles = 1, empty = false, implicit = CONTROL, dt = H, variable_dt = false)
    first = empty ? (1:0) : (1:4)
    second = empty ? (1:0) : (1:2)
    a = population(
        1.0,
        2.0,
        [0.02, 3.96, 1.49, 0.75][first],
        ([-0.7, 0.8, 0.6, -0.1][first], [0.12, -0.06, -0.3, 0.2][first], 0.15),
        0.25,
    )
    b = population(-1.0, 1.0, [2.51, 1.25][second], ([-0.5, 0.2][second], -0.1, -0.2), 0.375)
    E = (0.25 .* sinpi.((0:8) ./ 8), 0.375 .* sinpi.((0:8) ./ 4))
    B = (0.125 .* cospi.((0.5:7.5) ./ 8), 0.25 .* cospi.((0.5:7.5) ./ 4))
    return cuda_yee_pec_em_stepper(
        (8,),
        (4.0,),
        [a, b];
        c = C,
        dt,
        E,
        B,
        left_electric = -0.25,
        relativistic = rel,
        implicit,
        subcycles,
        variable_dt,
    )
end

snapshot(st) = cuda_yee_em_host_snapshot(st)

# Split at exact cell-plane crossing times, then integrate each affine
# piece at its half-time. The side is known from the supplied trajectory.
function residuals(a, b, rel)
    E = map((x, y) -> (x + y) / 2, a.fields.E, b.fields.E)
    B = map((x, y) -> (x + y) / 2, a.fields.B, b.fields.B)
    I = (zeros(8), zeros(9), zeros(9))
    walls = zeros(2)
    K = 0.0
    γ(v) = rel ? inv(sqrt(1 - dot(v, v) / C^2)) : 1.0
    for (s, (old, new)) in enumerate(zip(a.species, b.species))
        for i in eachindex(old.weight)
            side = s == 1 && i <= 2 ? i : 0
            x = old.x[1][i]
            v, w = [z[i] for z in old.v], [z[i] for z in new.v]
            if !iszero(side)
                w[1] = -w[1]
            end
            pa, pb = γ(v) * v, γ(w) * w
            u = (pa + pb) / (γ(v) + γ(w))
            K += old.weight[i] * old.m * dot(w, w) * γ(w)^2 / (γ(w) + 1)
            t = iszero(side) ? H : ((side == 1 ? 0.0 : 4.0) - x) / u[1]
            @test 0 < t <= H
            y = x + t * u[1] - (H - t) * u[1]
            @test new.x[1][i] ≈ y atol = 8eps()
            force = zeros(3)
            for (start, stop, parity) in ((0.0, t, 1), (t, H, -1))
                start == stop && continue
                origin = x + t * u[1]
                times = [t + (plane - origin) / (parity * u[1]) for plane = 0:DX:4]
                cuts = sort([start; filter(z -> start < z < stop, times); stop])
                for (l, r) in zip(cuts, cuts[2:end])
                    δ = r - l
                    xm = origin + ((l + r) / 2 - t) * parity * u[1]
                    j = clamp(floor(Int, xm / DX) + 1, 1, 8)
                    f = xm / DX - (j - 1)
                    mass = old.weight[i] * old.q * δ / DX
                    I[1][j] += mass * parity * u[1]
                    for d = 2:3
                        I[d][j] += mass * (1 - f) * u[d]
                        I[d][j+1] += mass * f * u[d]
                    end
                    physical = [parity * u[1], u[2], u[3]]
                    electric = [E[1][j]; [(1 - f) * E[d][j] + f * E[d][j+1] for d = 2:3]]
                    physical_force = electric + cross(physical, [0, B[1][j], B[2][j]])
                    physical_force[1] *= parity
                    force .+= δ .* physical_force
                end
                if parity == 1 && !iszero(side)
                    walls[side] += 2 * old.weight[i] * (old.m * pa[1] + old.q * force[1])
                end
            end
            @test maximum(abs, pb - pa - (old.q / old.m) * force) <= 2.1e-13
        end
    end
    @test b.ledger.contacts == (1, 1)
    @test collect(b.ledger.wall_impulse) ≈ walls atol = 64eps()
    @test b.ledger.kinetic ≈ K atol = 32eps()
    @test b.ledger.wall_work == 0
    for d = 1:3
        @test b.last_impulse[d] ≈ I[d] atol = 32eps()
    end
    @test b.fields.E[1] ≈ a.fields.E[1] - I[1] atol = 16eps()
    for d = 1:2
        s = d == 1 ? 1 : -1
        @test b.fields.B[d] ≈ a.fields.B[d] + s * (H / DX) * diff(E[4-d]) atol = 16eps()
        J = I[d+1][2:end-1]
        Δ = b.fields.E[d+1][2:end-1] - a.fields.E[d+1][2:end-1]
        @test maximum(abs, Δ + J + s * (C^2 * H / DX) * diff(B[3-d])) <= 2e-13
    end
    work = DX * sum(dot(E[d], I[d]) for d = 1:3)
    @test abs(work) > 1e-5
    @test b.ledger.current_work ≈ work atol = 32eps()
    @test max(abs(b.ledger.field_work_defect), abs(b.ledger.particle_work_defect)) < 2e-13
    @test max(b.ledger.continuity_residual, b.ledger.gauss_residual) < 16eps()
    @test 1 < b.ledger.nonlinear.iterations <= CONTROL.max_iterations
    @test b.ledger.nonlinear.velocity_residual < 2.1e-13
    @test b.ledger.nonlinear.ampere_residual < 2e-13
    @test b.ledger.nonlinear.scaled_residual <= 1
end

@testset "Maxwell and reflected Lorentz equations, relativistic=$rel" for rel in (false, true)
    st = example(rel)
    a = snapshot(st)
    @test a.schema == 5 + rel
    @test iszero(a.ledger.nonlinear.iterations)
    b = snapshot(step!(st))
    residuals(a, b, rel)
    @test cuda_yee_em_host_diagnostics(st).nonlinear == b.ledger.nonlinear
    # The explicit kick at the same timestep is a different solution.
    wrong = snapshot(step!(example(rel; implicit = nothing)))
    @test norm(wrong.fields.E[2] - b.fields.E[2]) > 1e-5

    macrostate = example(rel; subcycles = 2)
    small = example(rel; dt = H / 2)
    bigstep = snapshot(step!(macrostate))
    f, g = snapshot(step!(small)), snapshot(step!(small))
    @test bigstep.schema == 7 + rel
    @test isequal(bigstep.fields, g.fields)
    @test isequal(bigstep.species, g.species)
    @test bigstep.ledger.nonlinear.iterations ==
          f.ledger.nonlinear.iterations + g.ledger.nonlinear.iterations
    for name in (:ampere_residual, :velocity_residual, :scaled_residual)
        @test bigstep.ledger.nonlinear[name] ==
              max(f.ledger.nonlinear[name], g.ledger.nonlinear[name])
    end
    mktempdir() do dir
        raw, arc = joinpath(dir, "pic"), joinpath(dir, "arc")
        save_checkpoint(raw, macrostate)
        archive_run(arc, macrostate; rng_seed = 2026)
        expected = snapshot(step!(macrostate))
        for (load!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            dest = example(rel; empty = true, subcycles = 2)
            @test_throws ArgumentError load!(dest, path)
            load!(dest, path; resize = true)
            @test isequal(snapshot(dest), bigstep)
            @test isequal(snapshot(step!(dest)), expected)
            @test_throws ArgumentError load!(example(rel; implicit = nothing, subcycles = 2), path)
            @test_throws ArgumentError load!(example(!rel; subcycles = 2), path)
        end
        report = bigstep.ledger.nonlinear
        false_report = (; report..., iterations = report.iterations + 1)
        bad = (; bigstep..., ledger = (; bigstep.ledger..., nonlinear = false_report))
        serialize(raw, bad)
        @test_throws ArgumentError load_checkpoint!(macrostate, raw)
        @test isequal(snapshot(macrostate), expected)
    end
end

@testset "The coupled iteration and its scratch cannot publish partial results" begin
    for implicit in (
        true,
        (; CONTROL..., max_iterations = 0),
        (; CONTROL..., atol = 0.0),
        (; CONTROL..., rtol = NaN),
        (; CONTROL..., extra = 0),
    )
        @test_throws ArgumentError example(false; implicit)
    end
    for rel in (false, true)
        st = example(rel; implicit = (; CONTROL..., max_iterations = 1))
        a = snapshot(st)
        for _ = 1:2
            @test_throws "did not converge" step!(st)
            @test isequal(snapshot(st), a)
        end
        saved = st.iteration.velocity[1]
        st.iteration.velocity[1] = st.species[1].v
        @test_throws ArgumentError step!(st)
        st.iteration.velocity[1] = saved
        @test isequal(snapshot(st), a)
    end
end

@testset "Terminal and immediate reflection use incident momentum" begin
    for rel in (false, true)
        p = population(
            0.0,
            2.0,
            [0.0, 4.0, H / 2, 4 - H / 2],
            ([-0.5, 0.5, -0.5, 0.5], 0.0, 0.0),
            0.25,
        )
        st = cuda_yee_pec_em_stepper(
            (8,),
            (4.0,),
            p;
            dt = H,
            c = C,
            relativistic = rel,
            implicit = CONTROL,
        )
        b = snapshot(step!(st))
        @test b.ledger.contacts == (2, 2)
        @test b.ledger.wall_impulse[1] ≈ -(rel ? inv(sqrt(1 - (0.5 / C)^2)) : 1) rtol = 4eps()
        @test b.ledger.wall_impulse[1] == -b.ledger.wall_impulse[2]
        @test b.species[1].v[1] == [0.5, -0.5, 0.5, -0.5]
        @test b.species[1].x[1] == [H / 2, 4 - H / 2, 0.0, 4.0]
    end
end

@testset "Variable synchronized PEC intervals, rel=$rel, s=$s, implicit=$coupled" for rel in
                                                                                      (false, true),
    s in (1, 2),
    coupled in (false, true)

    method = coupled ? CONTROL : nothing
    function cavity(; empty = false, variable_dt = true)
        example(rel; subcycles = s, empty, implicit = method, dt = H / 2, variable_dt)
    end
    st = cavity()
    fixed = example(rel; subcycles = s, implicit = method)
    a = snapshot(st)
    @test a.schema == 9 + rel + 2 * (s - 1) + 4coupled
    @test a.interval === (time = 0.0, step = 0, dt = 0.0)
    @test snapshot(step!(st; dt = 0)) == a
    ctx, stream = CUDA.context(), CUDA.stream()
    @test_throws ArgumentError step!(fixed; dt = H / 2)
    b = snapshot(step!(st; dt = H))
    ref = snapshot(step!(fixed))
    @test b.interval === (time = 0.0, step = 0, dt = H)
    @test cuda_yee_em_host_diagnostics(st).interval === b.interval
    @test isequal(b.species, ref.species)
    @test isequal(b.fields, ref.fields)
    @test isequal(b.last_impulse, ref.last_impulse)
    @test isequal(b.ledger, ref.ledger)
    coupled && s == 1 && residuals(a, b, rel)
    # The default remains the constructor interval even after a longer call.
    c = snapshot(step!(st))
    @test c.interval === (time = H, step = 1, dt = H / 2)
    @test c.time == H + H / 2
    d = snapshot(step!(st, 3H / 4))
    @test d.interval === (time = c.time, step = 2, dt = 3H / 4)
    @test d.time == c.time + 3H / 4
    for bad in (s * maxwell_cfl(st), -H, Inf, NaN, floatmin(Float64), eps(d.time) / 4)
        @test_throws ArgumentError step!(st; dt = bad)
        @test isequal(snapshot(st), d)
    end
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 2026)
        expected = snapshot(step!(st, H / 4))
        for (loader, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            target = cavity(; empty = true)
            @test_throws ArgumentError loader(target, path)
            loader(target, path; resize = true)
            @test isequal(snapshot(target), d)
            @test isequal(snapshot(step!(target, H / 4)), expected)
            @test_throws ArgumentError loader(cavity(; variable_dt = false), path)
        end
        for bad in (
            (; d..., schema = d.schema - 8),
            (; d..., time = nextfloat(d.time)),
            (; d..., interval = (; d.interval..., step = 1)),
            (; d..., interval = (; d.interval..., dt = 0.0)),
            # A valid clock paired with the wrong physical trajectory.
            (; d..., time = c.time + H / 2, interval = (; d.interval..., dt = H / 2)),
            # A plausible second step with an impossible first interval.
            (; c..., time = 2.0 + H / 2, interval = (; c.interval..., time = 2.0)),
            (; d..., time = 4.0 + 3H / 4, interval = (; d.interval..., time = 4.0)),
            (; d..., time = 3H / 4, interval = (; d.interval..., time = 2floatmin(Float64))),
        )
            serialize(raw, bad)
            @test_throws ArgumentError load_checkpoint!(st, raw)
            @test isequal(snapshot(st), expected)
        end
    end
    @test CUDA.context() == ctx && CUDA.stream() === stream
end

@testset "Nonbinary subcycles and rejected variable Picard trials" begin
    for rel in (false, true)
        a = example(rel; subcycles = 3, dt = 3H / 2, variable_dt = true)
        opening = snapshot(a)
        @test_throws ArgumentError step!(a, H)
        @test isequal(snapshot(a), opening)
        b = snapshot(step!(a, 3H))
        ref = example(rel)
        for _ = 1:3
            step!(ref)
        end
        @test isequal(b.fields, snapshot(ref).fields)
        @test isequal(b.species, snapshot(ref).species)
        @test b.time == 3H
        weak = example(
            rel;
            subcycles = 2,
            variable_dt = true,
            implicit = (; CONTROL..., max_iterations = 1),
        )
        before = snapshot(weak)
        @test_throws "did not converge" step!(weak, 3H / 4)
        @test isequal(snapshot(weak), before)
    end
end

@testset "Scaling a PEC step agrees with independent coefficient construction" begin
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
    for rel in (false, true), implicit in (nothing, CONTROL), s in (1, 2, 3)
        st = example(rel; dt = s * H / 2, subcycles = s, implicit, variable_dt = true)
        cfg = snapshot(st).configuration
        for k in (-980, -100, -2, -1, 0, 1)
            h = ldexp(cfg.dt, k)
            @test isequal(ext._cyp_rescale(cfg, h), ext._cyp_rebuild(cfg, h))
        end
        @test ext._cyp_rescale(cfg, 3cfg.dt / 2) === nothing
        @test ext._cyp_rescale(cfg, 4cfg.dt) === nothing
        @test ext._cyp_rescale(cfg, s * floatmin(Float64)) === nothing
    end
end

@testset "Variable PEC half duration before rounding" begin
    low = 2floatmin(Float64)
    @test prevfloat(low) / 2 == floatmin(Float64)
    for s in (1, 2), implicit in (nothing, CONTROL)
        function build(dt)
            p = population(1.0, 1.0, Float64[], (0, 0, 0), 0.0)
            return cuda_yee_pec_em_stepper(
                (4,),
                (4.0,),
                p;
                dt,
                implicit,
                subcycles = s,
                variable_dt = true,
            )
        end
        invalid, valid = s * prevfloat(low), s * low
        @test_throws ArgumentError build(invalid)
        st = build(s / 8)
        before = snapshot(st)
        @test_throws ArgumentError step!(st; dt = invalid)
        @test isequal(snapshot(st), before)
        for i = 1:3
            @test snapshot(step!(st; dt = valid)).time == i * valid
        end
        mktempdir() do dir
            path = joinpath(dir, "pec")
            save_checkpoint(path, st)
            dest = build(s / 8)
            load_checkpoint!(dest, path)
            @test isequal(snapshot(dest), snapshot(st))
            first = snapshot(step!(build(s / 8); dt = valid))
            interval = (; first.interval..., dt = invalid)
            serialize(path, (; first..., interval, time = invalid))
            @test_throws ArgumentError load_checkpoint!(dest, path)
            @test isequal(snapshot(dest), snapshot(st))
        end
    end
end

@testset "Clock bounds include exactly representable fine intervals" begin
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
    for s in (1, 2, 3, 5, 8, 65, 210), limit in (0.2, 1.0, nextfloat(1.0), 2.0^1018)
        lo, hi = ext._cyp_bounds(s, limit)
        Q = Rational{BigInt}
        @test Q(lo) == s * Q(2floatmin(Float64))
        valid(h) = isfinite(h) && Q(h / s) * s == Q(h) && h / s < limit
        @test valid(hi)
        h = nextfloat(hi)
        while isfinite(h) && Q(h) < s * Q(limit)
            @test !valid(h)
            h = nextfloat(h)
        end
    end
    for s in (1, 3)
        p = population(1.0, 1.0, Float64[], (0, 0, 0), 0.0)
        st = cuda_yee_pec_em_stepper(
            (4,),
            (4.0,),
            p;
            dt = s / 8,
            c = 1.0,
            subcycles = s,
            variable_dt = true,
        )
        for i = 1:3
            step!(st)
        end
        a = snapshot(st)
        mktempdir() do dir
            path = joinpath(dir, "bad")
            for start in (2.0s, (4s - 1) * floatmin(Float64))
                interval = (; a.interval..., time = start)
                serialize(path, (; a..., interval, time = start + interval.dt))
                @test_throws ArgumentError load_checkpoint!(st, path)
                @test isequal(snapshot(st), a)
            end
        end
    end
end

include("support/cuda_pec_defects.jl")
