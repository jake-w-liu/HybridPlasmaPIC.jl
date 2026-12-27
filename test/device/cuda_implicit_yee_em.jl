using HybridPlasmaPIC, Test
using Serialization: serialize
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() ||
    error("The implicit Yee suite requires an NVIDIA GPU and cuFFT")
CUDA.allowscalar(false)

include("support/cuda_implicit_yee_em.jl")
report(st) = cuda_implicit_yee_em_host_diagnostics(st).latest
empty_population() = resident(ParticleSet{1,Float64}(0; q = -1, m = 1))

@testset "Implicit Yee, both vacuum polarizations beyond the explicit CFL" begin
    n, L, c, h = 8, 4.0, 3.5, 0.375
    alternating = (-1.0) .^ (0:(n-1))
    E = (zeros(n), 0.25 .* alternating, -0.5 .* alternating)
    B = (fill(0.125, n), 0.0625 .* alternating, 0.125 .* alternating)
    st = cuda_implicit_yee_em_stepper(
        (n,),
        (L,),
        empty_population();
        c,
        dt = h,
        E = map(device, E),
        B = map(device, B),
    )
    @test st isa CUDAImplicitYeeEMPICStepper
    @test_throws ArgumentError step!(st)
    @test init!(st) === st
    @test report(st) === nothing
    # The staggered Nyquist eigenvalues are ±2ic/dx. Midpoint rotates
    # Ey + i*c*Bz and Ez + i*c*By in opposite directions.
    angle = 2atan(h * c / (L / n))
    for k = 1:4
        @test step!(st) === st
        a = snapshot(st)
        @test a.fields.B[1] == B[1]
        @test all(v -> all(iszero, v), a.impulse)
        for (d, sign) in ((2, 1), (3, -1))
            before = E[d] + im * c * B[5-d]
            after = a.fields.E[d] + im * c * a.fields.B[5-d]
            @test after ≈ cis(sign * k * angle) .* before atol = 1e-10
        end
        @test abs(report(st).work.energy_defect) < 1e-12
    end
end

function oscillator(h; options...)
    n, L = 8, 4.0
    ps = ParticleSet{1,Float64}(n; q = -1, m = 1)
    ps.x[1] .= (0:(n-1)) .* (L / n) .+ 0.0625
    fill!(ps.weight, L / n)
    for (v, u) in zip(ps.v, (0.125, -0.25, 0.125))
        fill!(v, u)
    end
    return init!(
        cuda_implicit_yee_em_stepper(
            (n,),
            (L,),
            resident(ps);
            dt = h,
            background_charge = 1,
            atol = 1e-14,
            rtol = 1e-13,
            options...,
        ),
    )
end

@testset "Self-consistent plasma oscillator, midpoint phase and order" begin
    errors = map((4, 8)) do steps
        h = 1.0 / steps
        st = oscillator(h)
        initial = snapshot(st)
        for _ = 1:steps
            step!(st)
        end
        a = snapshot(st)
        phase = steps * 2atan(h / 2)
        for d = 1:3
            speed = initial.species[1].v[d]
            @test a.species[1].v[d] ≈ cos(phase) .* speed atol = 1e-10
            @test a.fields.E[d] ≈ sin(phase) .* speed atol = 1e-10
        end
        @test a.species[1].x[1] ≈ initial.species[1].x[1] + sin(phase) .* initial.species[1].v[1] atol = 1e-10
        @test a.latest.iterations > 1
        abs(a.fields.E[1][1] - 0.125sin(1.0))
    end
    @test 3.8 < errors[1] / errors[2] < 4.2
end

function check_work(st, saved)
    old, new, dx = saved.opening.fields, saved.fields, L / N
    kinetic = sum(zip(saved.opening.particles, saved.species)) do (before, ps)
        ps.m / 2 * sum(sum(ps.weight .* (ps.v[d] .^ 2 .- before[d+1] .^ 2)) for d = 1:3)
    end
    field =
        dx / 2 * sum(
            sum(new.E[d] .^ 2 .- old.E[d] .^ 2) + C^2 * sum(new.B[d] .^ 2 .- old.B[d] .^ 2) for
            d = 1:3
        )
    grid = dx / 2 * sum(sum(saved.impulse[d] .* (old.E[d] .+ new.E[d])) for d = 1:3)
    work = report(st).work
    @test Float64(work.kinetic) ≈ kinetic atol = 5e-15
    @test Float64(work.grid) ≈ grid atol = 5e-15
    @test Float64(work.field) ≈ field atol = 5e-15
    @test abs(work.energy_defect) < 1e-11
    @test work.energy_defect ==
          work.particle_defect + work.coordinate_defect + work.assembly_defect + work.field_defect
    @test abs(work.assembly_defect) < 1e-14
    @test abs(work.field_defect) < 1e-13
end

@testset "CPU triangular clouds, signed seam crossings and actual endpoint rows, variable=$variable" for variable in
                                                                                                         (
    false,
    true,
)
    host = signed_case()
    grid = YeeGrid((N,), (L,); boundaries = (:periodic,))
    cpu = ImplicitYeeEMPICStepper(
        grid,
        host;
        c = C,
        shape = YeeTriangularCloud(L / N),
        nonlinear_rtol = 1e-12,
    )
    foreach(copyto!, cpu.fields.E, E0)
    foreach(copyto!, cpu.fields.B, B0)
    init!(cpu, host)
    st = init!(coupled(; variable_dt = variable))
    @test st.fields.E[1] isa CUDA.CuArray
    @test st.species[1].v[1] isa CUDA.CuArray
    schedule = variable ? (H, H / 3, 3H / 4, H / 2, H) : (H, H, H)
    time = 0.0
    for (k, h) in enumerate(schedule)
        step!(cpu, host, h)
        variable ? step!(st; dt = h) : step!(st)
        a = snapshot(st)
        if variable
            @test a.interval == (time = time, step = k - 1, dt = h)
        end
        time += h
        @test (a.time, a.step) == (time, k)
        if k == 1
            @test a.species[1].x[1][1] < 0.25
            @test a.species[2].x[1][1] > L - 0.25
        end
        for (ps, oracle) in zip(a.species, host)
            @test only(ps.x) ≈ only(oracle.x) atol = 1e-9
            for d = 1:3
                @test ps.v[d] ≈ oracle.v[d] atol = 1e-9
            end
        end
        for d = 1:3
            @test a.fields.E[d] ≈ cpu.fields.E[d] atol = 1e-9
            @test a.fields.B[d] ≈ cpu.fields.B[d] atol = 1e-9
            @test a.impulse[d] ≈ h .* cpu.J[d] atol = 1e-9
            @test maximum(abs, a.impulse[d]) > 1e-5
        end
        @test (L / N) .* a.fields.rho ≈ Float64.(cpu.charge_np1) atol = 1e-9
        r = a.latest
        @test max(r.velocity_residual, r.ampere_residual, r.faraday_residual) <= 1.1e-12
        @test max(r.gauss, r.continuity) < 1e-13
        check_work(st, a)
    end
end

@testset "Changed-count reconstruction and rejected replay preserve the destination" begin
    mktempdir() do dir
        raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
        st = init!(coupled())
        for step = 0:2
            a = snapshot(st)
            save_checkpoint(raw, st)
            archive_run(archive, st; rng_seed = 17)
            @test load_archive(archive).meta.backend == "CUDA"
            step!(st)
            continued = snapshot(st)
            for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
                prior = [ParticleSet{1,Float64}(0; q = ps.q, m = ps.m) for ps in signed_case()]
                target = coupled(prior)
                @test restore!(target, path) === target
                @test isequal(snapshot(target), a)
                step!(target)
                @test isequal(snapshot(target), continued)
            end
            step > 0 || continue
            for bad in (
                merge(a, (; time = nextfloat(a.time))),
                merge(a, (; schema = 2)),
                merge(a, (; latest = merge(a.latest, (; iterations = a.latest.iterations + 1)))),
            )
                serialize(raw, bad)
                @test_throws ArgumentError load_checkpoint!(st, raw)
                @test isequal(snapshot(st), continued)
            end
            for edit! in (
                b -> b.fields.B[2][1] += 0.1,
                b -> b.opening.particles[1][3][2] += 0.1,
                b -> b.impulse[3][2] += 0.1,
                b -> b.species[2].v[3][1] += 0.1,
            )
                bad = deepcopy(a)
                edit!(bad)
                serialize(raw, bad)
                @test_throws ArgumentError load_checkpoint!(st, raw)
                @test isequal(snapshot(st), continued)
            end
        end
    end
end

@testset "Admission, implicit iteration exhaustion and a late orbit failure" begin
    @test_throws ArgumentError coupled(; max_iterations = 0)
    @test_throws ArgumentError coupled(; dt = 0)
    @test_throws ArgumentError coupled(; B = map(device, (collect(1.0:N), B0[2], B0[3])))
    @test_throws ArgumentError init!(coupled(; background_charge = 0.25))
    @test_throws ArgumentError cuda_implicit_yee_em_stepper(
        (7,),
        (1.0,),
        empty_population();
        dt = H,
    )
    duplicate = empty_population()
    @test_throws ArgumentError cuda_implicit_yee_em_stepper(
        (N,),
        (L,),
        [duplicate, duplicate];
        dt = H,
    )

    st = oscillator(0.25; max_iterations = 1)
    before = snapshot(st)
    @test step!(st; dt = 0) === st
    @test_throws ArgumentError step!(st; dt = 0.125)
    @test_throws ArgumentError step!(st)
    @test isequal(snapshot(st), before)
    @test init!(st) === st

    # A zero-weight marker still feels the force. On step two the opening
    # velocity gives 3/8 cell and the next iterate would cross 9/16 cell.
    ps = ParticleSet{1,Float64}(1; q = 1, m = 1)
    ps.weight[1] = 0.0
    ps.x[1][1] = 1.25
    late = init!(
        cuda_implicit_yee_em_stepper((8,), (8.0,), resident(ps); dt = 0.5, mean_electric_x = 1.5),
    )
    step!(late)
    accepted = snapshot(late)
    @test only(accepted.species[1].v[1]) == 0.75
    for _ = 1:2
        @test_throws ArgumentError step!(late)
        @test isequal(snapshot(late), accepted)
    end
    scratch = late.candidate
    late.candidate = late.fields
    @test_throws ArgumentError step!(late)
    late.candidate = scratch
    @test isequal(snapshot(late), accepted)
end

@testset "A rejected transverse RHS stays rejected through both transforms" begin
    # The half-step curl of Bz is subnormal. Ey hides it on addition, so
    # checking only the final fields would lose the original failure.
    n = 8
    B = (zeros(n), zeros(n), [floatmin(Float64); zeros(n - 1)])
    E = (zeros(n), ones(n), zeros(n))
    st = init!(
        cuda_implicit_yee_em_stepper(
            (n,),
            (8.0,),
            empty_population();
            dt = 0.25,
            c = 1.0,
            E = map(device, E),
            B = map(device, B),
        ),
    )
    before = snapshot(st)
    for _ = 1:2
        @test_throws ["implicit Yee field solve", "category 5", "component 5"] step!(st)
        @test isequal(snapshot(st), before)
    end
end

@testset "First-trial acceptance owns a separate endpoint" begin
    ps = ParticleSet{1,Float64}(1; q = 0)
    ps.x[1][1] = 7.875
    for d = 1:3
        ps.v[d][1] = (0.75, -0.5, 0.25)[d]
    end
    st = init!(
        cuda_implicit_yee_em_stepper((8,), (8.0,), [resident(ps)]; dt = 0.25, max_iterations = 1),
    )
    for k = 1:4
        before = only(st.species).v
        s = snapshot(step!(st))
        @test s.latest.iterations == 1
        @test only(s.species).v == ps.v
        @test only(s.species).x[1][1] == mod(7.875 + 0.1875k, 8)
        @test all(d -> !Base.mightalias(before[d], only(st.species).v[d]), 1:3)
        @test all(d -> Array(before[d]) == ps.v[d], 1:3)
        mktempdir() do dir
            path = joinpath(dir, "saved")
            save_checkpoint(path, st)
            @test isequal(snapshot(load_checkpoint!(st, path)), s)
        end
    end
end

@testset "The next species cannot erase a failed force" begin
    # Both tracers have no weight. The first charged tracer has a normal
    # kick coefficient but cannot represent its change under the mean E.
    function tracer(q)
        ps = ParticleSet{1,Float64}(1; q, m = 1)
        ps.weight[1] = 0.0
        return resident(ps)
    end
    for reverse_order in (false, true)
        rows = [tracer(8floatmin(Float64)), tracer(1.0)]
        reverse_order && reverse!(rows)
        st = init!(
            cuda_implicit_yee_em_stepper((8,), (8.0,), rows; dt = 0.25, mean_electric_x = 0.25),
        )
        before = snapshot(st)
        for _ = 1:2
            @test_throws ["particle residual", "category 5", "component 4"] step!(st)
            @test isequal(snapshot(st), before)
        end
    end
end

@testset "Alternating intervals use each midpoint phase" begin
    errors = map((2, 4, 8, 16)) do m
        st = oscillator(1 / 8; variable_dt = true)
        initial = snapshot(st)
        phase = 0.0
        for _ = 1:m, h in (1 / (4m), 3 / (4m))
            step!(st; dt = h)
            phase += 2atan(h / 2)
        end
        a = snapshot(st)
        @test a.time == 1.0 && a.step == 2m
        for d = 1:3
            speed = initial.species[1].v[d]
            @test a.species[1].v[d] ≈ cos(phase) .* speed atol = 1e-10
            @test a.fields.E[d] ≈ sin(phase) .* speed atol = 1e-10
        end
        @test a.species[1].x[1] ≈ initial.species[1].x[1] + sin(phase) .* initial.species[1].v[1] atol = 1e-10
        abs(a.fields.E[1][1] - 0.125sin(1.0))
    end
    orders = log2.(collect(errors[1:end-1]) ./ collect(errors[2:end]))
    @test all(1.94 .< orders .< 2.04)
    get(ENV, "HPIC_CUDA_IMPLICIT_REPORT", "") == "1" && println((; errors, orders))
end

@testset "Opening clock and detached variable-step replay" begin
    st = init!(coupled(; variable_dt = true))
    mktempdir() do dir
        raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
        for h in (0.0, H / 2, H / 4, H / 3)
            step!(st; dt = h)
            a = snapshot(st)
            @test a.schema == 2 && a.interval.dt == h
            @test cuda_implicit_yee_em_host_diagnostics(st).interval === a.interval
            save_checkpoint(raw, st)
            archive_run(archive, st; rng_seed = 23)
            for (load!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
                target = coupled(
                    [ParticleSet{1,Float64}(0; q = p.q, m = p.m) for p in signed_case()];
                    variable_dt = true,
                )
                @test load!(target, path) === target
                @test isequal(snapshot(target), a)
                control = coupled(; variable_dt = true)
                load_checkpoint!(control, raw)
                step!(control)
                step!(target; dt = H)
                @test isequal(snapshot(target), snapshot(control))
                @test_throws ArgumentError load!(coupled(), path)
            end
            for bad in (
                (; a..., schema = 1),
                (; a..., step = a.step + 1),
                (; a..., time = nextfloat(a.time)),
                (; a..., interval = (; a.interval..., dt = NaN)),
                (; a..., interval = (; a.interval..., time = 0.25)),
                (; a..., interval = (; a.interval..., step = typemax(Int))),
            )
                serialize(raw, bad)
                @test_throws ArgumentError load_checkpoint!(st, raw)
                @test isequal(snapshot(st), a)
            end
            if a.step > 1
                # The forged interval adds up but the saved trajectory was
                # integrated with a different duration.
                bogus = (time = a.time - h / 2, step = a.step - 1, dt = h / 2)
                @test bogus.time + bogus.dt == a.time
                serialize(raw, (; a..., interval = bogus))
                @test_throws ArgumentError load_checkpoint!(st, raw)
                @test isequal(snapshot(st), a)
            end
            @test step!(st; dt = 0) === st
            @test isequal(snapshot(st), a)
            for width in (Inf, NaN, -H, 1e300, nextfloat(0.0))
                @test_throws ArgumentError step!(st; dt = width)
                @test isequal(snapshot(st), a)
            end
        end
    end
    # A converged small interval followed by budget exhaustion.
    constrained = oscillator(1 / 32; variable_dt = true, max_iterations = 5)
    step!(constrained; dt = 1 / 256)
    before = snapshot(constrained)
    @test_throws "midpoint iteration budget" step!(constrained; dt = 0.75)
    @test isequal(snapshot(constrained), before)
    step!(constrained; dt = 1 / 256)
    @test snapshot(constrained).step == 2
end

@testset "Multi-cell PCS impulses, both signs and both seams, variable=$variable" for variable in
                                                                                      (false, true)
    host = fast_case()
    grid = YeeGrid((N,), (L,); boundaries = (:periodic,))
    cpu = ImplicitYeeEMPICStepper(
        grid,
        host;
        c = C,
        shape = YeeTriangularCloud(L / N),
        nonlinear_rtol = 1e-12,
    )
    foreach(copyto!, cpu.fields.E, E0)
    foreach(copyto!, cpu.fields.B, B0)
    init!(cpu, host)
    make(p = fast_case(); limit = 5) = coupled(p; variable_dt = variable, max_crossings = limit)
    st = init!(make())
    @test snapshot(st).schema == (variable ? 4 : 3)
    schedule = variable ? (H, H / 3, 3H / 4) : (H, H, H)
    for (k, h) in enumerate(schedule)
        step!(cpu, host, h)
        variable ? step!(st; dt = h) : step!(st)
        a = snapshot(st)
        if k == 1
            @test a.species[1].x[1][1] > 1
            @test L / 2 < a.species[2].x[1][1] < L - 1
        end
        for (ps, oracle) in zip(a.species, host)
            @test only(ps.x) ≈ only(oracle.x) atol = 1e-9
            for d = 1:3
                @test ps.v[d] ≈ oracle.v[d] atol = 1e-9
            end
        end
        for d = 1:3
            @test a.fields.E[d] ≈ cpu.fields.E[d] atol = 1e-9
            @test a.fields.B[d] ≈ cpu.fields.B[d] atol = 1e-9
            @test a.impulse[d] ≈ h .* cpu.J[d] atol = 1e-9
        end
        @test (L / N) .* a.fields.rho ≈ Float64.(cpu.charge_np1) atol = 1e-9
        r = a.latest
        @test max(r.velocity_residual, r.ampere_residual, r.faraday_residual) <= 1.1e-12
        @test max(r.gauss, r.continuity) < 1e-13
        check_work(st, a)
    end
    mktempdir() do dir
        raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(archive, st; rng_seed = 17)
        a = snapshot(st)
        next = snapshot(step!(st))
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
            ps = [ParticleSet{1,Float64}(0; q = p.q, m = p.m) for p in fast_case()]
            target = make(ps)
            @test restore!(target, path) === target
            @test isequal(snapshot(target), a)
            @test isequal(snapshot(step!(target)), next)
            @test_throws ArgumentError restore!(make(; limit = 4), path)
            @test_throws ArgumentError restore!(make(; limit = 0), path)
        end
        for bad in ((; a..., schema = a.schema - 2), deepcopy(a))
            if bad.schema == a.schema
                bad.impulse[1][1] += 0.01
            end
            serialize(raw, bad)
            @test_throws ArgumentError load_checkpoint!(st, raw)
            @test isequal(snapshot(st), next)
        end
    end
end

@testset "An entire winding leaves a nonzero integrated current, sign=$sgn" for sgn in (-1, 1)
    p = ParticleSet{1,Float64}(N; q = -1, m = 1)
    p.x[1] .= (0:(N-1)) .* (L / N) .+ 1 / 8
    p.weight .= L / N
    p.v[1] .= sgn * L / H
    st = init!(
        cuda_implicit_yee_em_stepper(
            (N,),
            (L,),
            resident(p);
            dt = H,
            max_crossings = N,
            background_charge = 1.0,
            mean_electric_x = -sgn * L / 2,
        ),
    )
    a = snapshot(step!(st))
    @test only(a.species[1].x) == only(p.x)
    @test a.species[1].v[1] == p.v[1]
    @test a.impulse[1] ≈ fill(-sgn * L, N) atol = 1e-13
    @test a.fields.E[1] ≈ fill(sgn * L / 2, N) atol = 1e-13
    @test max(a.latest.gauss, a.latest.continuity) < 1e-13
    @test abs(report(st).work.energy_defect) < 1e-11
end

@testset "Crossing count and one-period bounds are transactional" begin
    for bad in (-1, true, N + 1)
        @test_throws ArgumentError coupled(; max_crossings = bad)
    end
    for limit in (1, N)
        ps = fast_case()
        limit == N && (ps[2].v[1][end] = -1.125L / H)
        st = init!(coupled(ps; max_crossings = limit))
        before = snapshot(st)
        @test_throws ArgumentError step!(st)
        @test isequal(snapshot(st), before)
    end
end

function proper_energy(species)
    sum(species) do ps
        sum(eachindex(ps.weight)) do i
            u2 = sum(a -> BigFloat(a[i])^2, ps.v)
            BigFloat(ps.weight[i]) * ps.m * u2 / (sqrt(1 + u2 / BigFloat(C)^2) + 1)
        end
    end
end

@testset "Implicit proper momenta, sign, seam, work and replay" for variable in (false, true),
    limit in (0, 5)

    case = limit == 0 ? signed_case : fast_case
    host = case()
    grid = YeeGrid((N,), (L,); boundaries = (:periodic,))
    cpu = ImplicitYeeEMPICStepper(
        grid,
        host;
        c = C,
        shape = YeeTriangularCloud(L / N),
        kinematics = :relativistic,
        nonlinear_rtol = 1e-12,
    )
    foreach(copyto!, cpu.fields.E, E0)
    foreach(copyto!, cpu.fields.B, B0)
    init!(cpu, host)
    build(p = case()) =
        coupled(p; variable_dt = variable, max_crossings = limit, kinematics = :relativistic)
    st = init!(build())
    seed = snapshot(st)
    expected = 5 + Int(variable) + 2Int(limit > 0)
    @test seed.schema == expected
    @test seed.configuration.motion == :proper_velocity_discrete_gradient
    opening = seed
    for (k, h) in enumerate(variable ? (H, H / 3, H / 2) : (H, H, H))
        step!(cpu, host, h)
        a = snapshot(step!(st; dt = h))
        @test a.step == k
        if k == 1
            @test only(a.species[1].x)[1] < L / 2
            @test only(a.species[2].x)[1] > L / 2
        end
        for (ps, oracle) in zip(a.species, host)
            @test only(ps.x) ≈ only(oracle.x) atol = 1e-9
            for d = 1:3
                @test ps.v[d] ≈ oracle.v[d] atol = 1e-9
            end
        end
        for d = 1:3
            @test a.fields.E[d] ≈ cpu.fields.E[d] atol = 1e-9
            @test a.fields.B[d] ≈ cpu.fields.B[d] atol = 1e-9
            @test a.impulse[d] ≈ h .* cpu.J[d] atol = 1e-9
        end
        r = report(st)
        @test max(r.gauss, r.continuity) < 1e-13
        @test max(r.velocity_residual, r.ampere_residual, r.faraday_residual) <= 1.1e-12
        kinetic = Float64(proper_energy(a.species) - proper_energy(opening.species))
        @test Float64(r.work.kinetic) ≈ kinetic atol = 5e-15
        @test abs(r.work.energy_defect) < 1e-11
        @test abs(r.work.assembly_defect) < 1e-14
        opening = a
    end
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 49)
        b = snapshot(step!(st))
        for (load!, file) in ((load_checkpoint!, raw), (load_archive!, arc))
            empty = [ParticleSet{1,Float64}(0; q = p.q, m = p.m) for p in case()]
            to = build(empty)
            load!(to, file)
            @test isequal(snapshot(to), opening)
            @test isequal(snapshot(step!(to)), b)
            @test_throws ArgumentError load!(
                coupled(case(); variable_dt = variable, max_crossings = limit),
                file,
            )
        end
        changed = deepcopy(opening)
        changed.opening.particles[1][2][1] += 0.25
        for bad in (changed, (; opening..., schema = expected - 4))
            serialize(raw, bad)
            @test_throws ArgumentError load_checkpoint!(st, raw)
            @test isequal(snapshot(st), b)
        end
    end
end

@testset "Implicit relativistic discrete gradient and rejection" begin
    @test_throws ArgumentError coupled(; kinematics = :boris)
    function inertial(u)
        p = ParticleSet{1,Float64}(1; q = 0, m = 1)
        only(p.x)[1] = 0.125
        p.v[1][1] = u
        p.weight[1] = 1
        return init!(
            cuda_implicit_yee_em_stepper(
                (8,),
                (8.0,),
                resident(p);
                dt = 0.25,
                kinematics = :relativistic,
            ),
        )
    end
    for u in (-2.0^18, -4.0, 0.0, 2.0^-32, 3.0, 2.0^18)
        st = inertial(u)
        a = snapshot(step!(st))
        @test only(a.species[1].v[1]) === u
        @test only(a.species[1].x[1]) ≈ mod(0.125 + u / (4 * hypot(1, u)), 8) atol = 4eps(8.0)
        @test iszero(report(st).work.kinetic)
    end
    late = inertial(2.0^30)
    before = snapshot(late)
    @test_throws ArgumentError step!(late)
    @test isequal(snapshot(late), before)
    fail = init!(coupled(; kinematics = :relativistic, max_iterations = 1))
    initial = snapshot(fail)
    @test_throws "iteration budget" step!(fail)
    @test isequal(snapshot(fail), initial)
end

include("support/cuda_implicit_response.jl")

include("support/cuda_implicit_defects.jl")
