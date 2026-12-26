# Longitudinal dynamics in a nonuniform stationary charge profile.
# Reconstruct every electric face in the reference by summing the
# differential Gauss law. Its one integration constant comes from the
# net particle displacement, using unwrapped positions in the reference.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical GPU and cuFFT required")
CUDA.allowscalar(false)
const L = 8.0
const K = 2pi / L
const C = 4.0
const X0 = 7.875
const U0 = 1.25
const BIAS = 1 / 8
const SOURCE = 1 / 4
const WEIGHT = 1 / 4

device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
background(n, w) = [w / L + SOURCE * cospi(2i / n) for i = 0:n-1]
radial(s, n) = abs(mod(s + n / 2, n) - n / 2)
node(d) = d <= 1 ? (4 - 6d^2 + 3d^3) / 6 : max(2 - d, 0.0)^3 / 6
face(d) = d <= 0.5 ? 0.75 - d^2 : max(1.5 - d, 0.0)^2 / 2
speed(u, rel) = rel ? u / hypot(1.0, u / C) : u

function reference(n, steps, rel)
    local_field = zeros(n)
    fixed = background(n, WEIGHT)
    function rates((x, u))
        if n == 0
            # Passive orbit in the continuum field of the fixed charges.
            return speed(u, rel), -(BIAS + SOURCE * sin(K * x) / K)
        end
        dx = L / n
        integral = 0.0
        for j = 0:n-1
            integral += fixed[j+1] * dx - WEIGHT * node(radial(x / dx - j, n))
            local_field[j+1] = integral
        end
        shift = BIAS + WEIGHT * (x - X0) / L - sum(local_field) / n
        acceleration = 0.0
        for j = 0:n-1
            acceleration -= face(radial(x / dx - j - 0.5, n)) * (local_field[j+1] + shift)
        end
        return speed(u, rel), acceleration
    end
    h = 1 / steps
    y = (X0, U0)
    for _ = 1:steps
        a = rates(y)
        b = rates(y .+ (h / 2) .* a)
        c = rates(y .+ (h / 2) .* b)
        d = rates(y .+ h .* c)
        y = y .+ (h / 6) .* (a .+ 2 .* (b .+ c) .+ d)
    end
    return y
end

function solver(n, steps, w, rel; empty = false)
    ps = ParticleSet{1,Float64}(empty ? 0 : 1; q = -1, m = 1)
    fill!(ps.x[1], X0)
    fill!(ps.v[1], U0)
    fill!(ps.weight, w)
    ions = ParticleSet{1,Float64}(
        map(device, ps.x),
        map(device, ps.v),
        device(ps.weight),
        device(ps.id),
        device(ps.tag),
        ps.q,
        ps.m,
    )
    cuda_implicit_yee_em_stepper(
        (n,),
        (L,),
        ions;
        background_charge = device(background(n, w)),
        mean_electric_x = BIAS,
        dt = 1 / steps,
        kinematics = rel ? :relativistic : :nonrelativistic,
        variable_dt = true,
        c = C,
        max_crossings = n,
        atol = 1e-14,
        rtol = 1e-13,
    )
end

function measure(n, steps, w, rel, exact)
    st = init!(solver(n, steps, w, rel))
    continuity = gauss = residual = 0.0
    defects = zeros(5)
    for _ = 1:steps
        step!(st)
        r = cuda_implicit_yee_em_host_diagnostics(st).latest
        continuity = max(continuity, r.continuity)
        gauss = max(gauss, r.gauss)
        residual = max(residual, r.velocity_residual, r.ampere_residual, r.faraday_residual)
        for (j, key) in enumerate((
            :energy_defect,
            :particle_defect,
            :coordinate_defect,
            :assembly_defect,
            :field_defect,
        ))
            defects[j] = max(defects[j], abs(Float64(getproperty(r.work, key))))
        end
    end
    s = cuda_implicit_yee_em_host_snapshot(st)
    row = only(s.species)
    x, u = only(only(row.x)) + L, only(row.v[1])
    field = sum(s.fields.E[1]) / n
    expected = BIAS + w * (x - X0) / L
    @test abs(field - expected) < 1e-12
    @test max(continuity, gauss) < 1e-12
    @test residual <= 1.1e-13
    @test maximum(defects) < 1e-11
    @test s.time == 1 && s.step == steps && s.fixed_charge == background(n, w)
    @test L < x < L + 2
    err = hypot(x - exact[1], u - exact[2])
    println((; n, steps, w, rel, x, u, field, err, residual, gauss, continuity, defects))
    return err
end

function study(rel)
    for n in (16, 0)
        ref = reference(n, 8192, rel)
        @test maximum(abs, ref .- reference(n, 4096, rel)) < 1e-11
        if n == 16
            errors = [measure(n, steps, WEIGHT, rel, ref) for steps in (8, 16, 32, 64)]
        else
            errors = [measure(count, 512, 0.0, rel, ref) for count in (16, 32, 64)]
        end
        orders = log2.(errors[1:end-1] ./ errors[2:end])
        println((; study = n == 0 ? :mesh : :time, rel, ref, orders))
        @test all(1.8 .< orders .< 2.2)
        @test last(errors) < 1e-3
    end
end

function continuation(mode, dir, rel)
    make(empty) = solver(16, 4, WEIGHT, rel; empty)
    raw, arc = joinpath(dir, string(rel) * ".raw"), joinpath(dir, string(rel) * ".archive")
    if mode == "write"
        st = init!(make(false))
        step!(st)
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 7)
        step!(st; dt = 1 / 8)
        save_checkpoint(raw * ".next", st)
    else
        expected = make(true)
        load_checkpoint!(expected, raw * ".next")
        for (load!, path) in ((load_archive!, arc), (load_checkpoint!, raw))
            st = make(true)
            load!(st, path)
            @test st.step == 1
            step!(st; dt = 1 / 8)
            @test isequal(
                cuda_implicit_yee_em_host_snapshot(st),
                cuda_implicit_yee_em_host_snapshot(expected),
            )
        end
    end
end

println((; julia = VERSION, cuda = pkgversion(CUDA), gpu = CUDA.name(CUDA.device())))
if isempty(ARGS)
    @testset "Stationary charge, time and space" begin
        for rel in (false, true)
            study(rel)
        end
    end
elseif length(ARGS) == 2 && ARGS[1] in ("write", "read")
    mode, dir = ARGS
    if mode == "write"
        ispath(dir) && error("use a new directory")
        mkdir(dir)
    end
    @testset "Nodal charge restart" begin
        for rel in (false, true)
            continuation(mode, dir, rel)
        end
    end
else
    error("expected no arguments or write/read followed by a directory")
end
