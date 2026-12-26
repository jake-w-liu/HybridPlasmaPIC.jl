using HybridPlasmaPIC, Test
using Serialization: serialize
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() ||
    error("The implicit Yee suite requires an NVIDIA GPU and cuFFT")
CUDA.allowscalar(false)

device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
resident(ps) = ParticleSet{1,Float64}(
    map(device, ps.x),
    map(device, ps.v),
    device(ps.weight),
    device(ps.id),
    device(ps.tag),
    ps.q,
    ps.m,
)
snapshot(st) = cuda_implicit_yee_em_host_snapshot(st)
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

function signed_case()
    electrons = ParticleSet{1,Float64}(4; q = -1, m = 1)
    ions = ParticleSet{1,Float64}(2; q = 2, m = 3)
    electrons.x[1] .= (4.48, 2.45, 1.0, 3.2)
    ions.x[1] .= (0.02, 1.51)
    electrons.v[1] .= (0.375, 0.4, -0.25, 0.25)
    ions.v[1] .= (-0.375, -0.25)
    electrons.weight .= (0.25, 0.125, 0.125, 0)
    ions.weight .= (0.1875, 0.0625)
    for ps in (electrons, ions)
        ps.v[2] .= 0.25 .* sin.(ps.x[1] .+ ps.m)
        ps.v[3] .= 0.25 .* cos.(ps.x[1] .- ps.q)
    end
    return [electrons, ions]
end

const N, L, C, H = 9, 4.5, 3.0, 0.25
const E0 = (fill(0.125, N), 0.25 .* sin.(1:N), 0.25 .* cos.(1:N))
const B0 = (fill(0.25, N), 0.125 .* cos.(1:N), -0.125 .* sin.(1:N))

function coupled(people = signed_case(); options...)
    return cuda_implicit_yee_em_stepper(
        (N,),
        (L,),
        map(resident, people);
        c = C,
        dt = H,
        mean_electric_x = 0.125,
        E = map(device, E0),
        B = map(device, B0),
        rtol = 1e-12,
        options...,
    )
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

@testset "CPU triangular clouds, signed seam crossings and actual endpoint rows" begin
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
    st = init!(coupled())
    @test st.fields.E[1] isa CUDA.CuArray
    @test st.species[1].v[1] isa CUDA.CuArray
    for k = 1:3
        step!(cpu, host, H)
        step!(st)
        a = snapshot(st)
        @test (a.time, a.step) == (k * H, k)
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
            @test a.impulse[d] ≈ H .* cpu.J[d] atol = 1e-9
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
