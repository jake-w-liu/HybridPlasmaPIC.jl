# On a periodic Cartesian grid of side m, planes of equal sum of
# indices carry identical cold velocities along the body diagonal.
# The independent reference below has only m degrees of freedom.
using HybridPlasmaPIC, Test, Random, Serialization, Statistics
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("An NVIDIA GPU and cuFFT are required")
CUDA.allowscalar(false)

const A = 1 / 16
wave(j, D, m) = A * cospi(2 * (j + D / 2) / m)
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function resident(ps::ParticleSet{D,T}) where {D,T}
    return ParticleSet{D,T}(
        map(dev, ps.x),
        map(dev, ps.v),
        dev(ps.weight),
        dev(ps.id),
        dev(ps.tag),
        ps.q,
        ps.m,
    )
end

# Each stratum translates the whole grid. Odd generators permute the
# subcell midpoints without repetition for power-of-two strata counts.
shift(s, d, P) = (mod((s - 1) * (1, 3, 5)[d], P) + 0.5) / P
function initial(I, D, m, s, P)
    angle = sum(d -> I[d] - 1 + shift(s, d, P), 1:D)
    return A * cospi(2angle / m)
end

function cold(D, m, T, h; empty = false, shape = CIC(), P = 1, velocity_bath = nothing)
    n = ntuple(_ -> m, D)
    L = ntuple(_ -> T(8), D)
    dx = T(8 / m)
    ps = ParticleSet{D,T}(empty ? 0 : P * prod(n); q = -one(T), m = one(T))
    if !empty
        for (i, I) in enumerate(CartesianIndices(n)), s = 1:P
            p = (i - 1) * P + s
            speed = T(initial(I, D, m, s, P))
            for d = 1:D
                ps.v[d][p] = speed
                ps.x[d][p] = T(I[d] - 1 + shift(s, d, P)) * dx
            end
            ps.weight[p] = dx^D / P
            ps.id[p] = p
            ps.tag[p] = D
        end
    end
    return init!(
        cuda_electrostatic_stepper(
            n,
            L,
            resident(ps);
            dt = T(h),
            shape,
            background_charge = 1,
            velocity_bath,
        ),
    )
end

# Enumerate CIC vertex multiplicities by the number b of upper faces.
# For phase l the wavevector has D identical components 2πl/L.
# The electrostatic acceleration is minus the interpolated field.
function reduced_rk4(D, m, steps; drag = 0.0)
    dx = 8 / m
    kernel = [
        sum(l -> 2sinpi(2l * (i - j) / m) / (D * (2π * l / 8)), 1:((m-1)÷2)) / m for i = 1:m,
        j = 1:m
    ]
    function rhs(z)
        u = z[:, 1]
        maximum(abs, u) < dx / 2 || error("reference trajectory left its initial cell")
        coeff =
            [binomial(D, b) * (0.5 - u[j] / dx)^(D - b) * (0.5 + u[j] / dx)^b for j = 1:m, b = 0:D]
        rho = [1 - sum(b -> coeff[mod1(i - b, m), b+1], 0:D) for i = 1:m]
        E = kernel * rho
        dv = [-sum(b -> coeff[j, b+1] * E[mod1(j + b, m)], 0:D) for j = 1:m]
        return hcat(z[:, 2], dv .- drag .* z[:, 2])
    end
    z = hcat(zeros(m), [wave(j, D, m) for j = 0:m-1])
    h = 1 / steps
    for _ = 1:steps
        k1 = rhs(z)
        k2 = rhs(z + h / 2 * k1)
        k3 = rhs(z + h / 2 * k2)
        k4 = rhs(z + h * k3)
        z .+= h / 6 * (k1 + 2k2 + 2k3 + k4)
    end
    return z
end

function trajectory(D, m, T, steps, reference, P = 1; velocity_bath = nothing)
    st = cold(D, m, T, 1 / steps; P, velocity_bath)
    for _ = 1:steps
        step!(st)
    end
    a = cuda_electrostatic_host_snapshot(st)
    @test a.step == steps && a.time == 1
    ps = only(a.species)
    errors = zeros(2)
    for (i, I) in enumerate(CartesianIndices(st.g.n)), s = 1:P, d = 1:D
        j = mod(sum(Tuple(I)) - D, m)
        p = (i - 1) * P + s
        start = (I[d] - 1 + shift(s, d, P)) * 8 / m
        displacement = Float64(ps.x[d][p]) - start
        if P > 1
            # The shifted layers include particles crossing the periodic seam.
            displacement -= 8round(displacement / 8)
        end
        velocity = Float64(ps.v[d][p])
        x, v =
            reference === nothing ?
            (initial(I, D, m, s, P) * sin(1), initial(I, D, m, s, P) * cos(1)) :
            (reference[j+1, 1], reference[j+1, 2])
        errors[1] = max(errors[1], abs(displacement - x) / A)
        errors[2] = max(errors[2], abs(velocity - v) / A)
    end
    @test all(isfinite, errors)
    return errors
end

function refine(D, T, counts)
    m = 8
    z = reduced_rk4(D, m, 512)
    @test maximum(abs, z - reduced_rk4(D, m, 256)) < 1e-12
    temporal = hcat([trajectory(D, m, T, steps, z) for steps in (4, 8, 16)]...)
    orders(e) = log2.(e[:, 1:2] ./ e[:, 2:3])
    torder = orders(temporal)
    @test all(p -> 1.85 < p < 2.15, torder)
    for P in counts
        mesh = hcat([trajectory(D, k, T, 128, nothing, P) for k in (8, 16, 32)]...)
        morder = orders(mesh)
        println((; D, T, P, temporal, torder, mesh, morder))
        flush(stdout)
        @test all(p -> 1.7 < p < 2.2, morder)
    end
end

function loading(D, T)
    m = 8
    n = ntuple(_ -> m, D)
    L = ntuple(_ -> T(m), D)
    # Uniform independent particles. Charge and energy use the full
    # physical mesh, including empty nodes and high frequency modes.
    for (name, seeds) in ((:fit, 1:16), (:held, 101:108))
        values = map((2, 8, 32)) do ppc
            k = prod(n) * ppc
            ps = ParticleSet{D,T}(k; q = -one(T), m = one(T))
            fill!(ps.weight, T(1 / ppc))
            ps.id .= 1:k
            rows = resident(ps)
            st = cuda_electrostatic_stepper(n, L, rows; dt = 1 / 16, background_charge = 1)
            v = map(seeds) do seed
                rng = Xoshiro(seed)
                for d = 1:D
                    copyto!(rows.x[d], T(m) .* rand(rng, T, k))
                end
                s = cuda_electrostatic_host_snapshot(init!(st))
                @test abs(sum(Float64, s.fields.rho) / prod(n)) < 8eps(T)
                fields = haskey(s.fields, :E) ? s.fields.E : (s.fields.Ex,)
                return sum(a -> sum(abs2, Float64.(a)), fields) / prod(n)
            end
            println((; D, T, name, ppc, v))
            sqrt(mean(v))
        end
        slope = log(first(values) / last(values)) / log(16)
        println((; D, T, name, values, slope))
        flush(stdout)
        @test 0.35 < slope < 0.65
    end
end

function exchange(mode, dir)
    for (D, m) in ((1, 8), (2, 6), (3, 4)),
        T in (Float32, Float64),
        shape in (NGP(), CIC(), TSC(), PCS())

        D == 1 && T === Float64 && shape isa Union{CIC,TSC} && continue
        st = cold(D, m, T, 1 / 16; empty = mode == "read", shape)
        path = joinpath(dir, string(D, "-", T, "-", nameof(typeof(shape))))
        archive = path * "-archive"
        expected = path * "-reference"
        if mode == "write"
            step!(st)
            step!(st)
            save_checkpoint(path, st)
            archive_run(archive, st; rng_seed = 45)
            serialize(expected, cuda_electrostatic_host_snapshot(step!(st)))
            continue
        end
        for (restore!, source) in ((load_checkpoint!, path), (load_archive!, archive))
            restore!(st, source)
            a = cuda_electrostatic_host_snapshot(st)
            @test isequal(
                merge(a, (runtime = nothing,)),
                merge(deserialize(path), (runtime = nothing,)),
            )
            b = cuda_electrostatic_host_snapshot(step!(st))
            r = deserialize(expected)
            x, y = only(b.species), only(r.species)
            @test (r.step, r.time) == (b.step, b.time)
            @test isequal(b.offsets, r.offsets) &&
                  x.x == y.x &&
                  x.weight == y.weight &&
                  x.tag == y.tag &&
                  x.id == y.id
            compare(p, q) = maximum(abs, p - q)
            error = max(
                compare(b.fields.rho, r.fields.rho),
                maximum(map(compare, r.fields.E, b.fields.E)),
                maximum(map(compare, x.v, y.v)),
            )
            @test error <= 32eps(T)
            println((; D, m, T, shape, source = basename(source), error))
            flush(stdout)
        end
    end
end

function costs(m, T, dir; velocity_bath = nothing)
    n = (m, m, m)
    setup() = cold(3, m, T, 1 / 32; velocity_bath)
    function sample(f, op, trial)
        r = CUDA.@timed f()
        println((; n, T, op, trial, r.time, r.cpu_bytes, r.gpu_bytes, peak = Sys.maxrss()))
        return r.value
    end
    st = setup()
    for trial = 1:5
        st = sample(setup, :setup, trial)
    end
    step!(st)
    for trial = 1:31
        sample(() -> step!(st), :step, trial)
    end
    a = cuda_electrostatic_host_snapshot(st)
    @test a.step == 32 && a.time == 1
    @test all(isfinite, a.fields.rho)
    @test all(e -> all(isfinite, e), a.fields.E)
    dest = setup()
    raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
    for (op, f) in (
        (:diagnose, () -> cuda_electrostatic_host_diagnostics(st)),
        (:save, () -> save_checkpoint(raw, st)),
        (:load, () -> load_checkpoint!(dest, raw)),
        (:archive, () -> archive_run(archive, st; rng_seed = 0)),
        (:resume, () -> load_archive!(dest, archive)),
    )
        f()
        for trial = 1:3
            sample(f, op, trial)
        end
        op in (:load, :resume) && @test isequal(a, cuda_electrostatic_host_snapshot(dest))
    end
    trace = (CUDA.@profile external = false step!(st)).device
    counts = Dict{Tuple{String,Int},Int}()
    for i in eachindex(trace.name)
        name = strip(trace.name[i])
        startswith(name, "[copy ") || continue
        key = (name, Int(trace.size[i]))
        counts[key] = get(counts, key, 0) + 1
    end
    @test !isempty(counts)
    for ((direction, bytes), calls) in sort!(collect(counts); by = first)
        println((; n, T, direction, bytes, calls))
    end
    flush(stdout)
end

# A full drag stage follows the field step. The resulting Lie splitting
# is first order. The same map with half a drag before the first step
# and the extra half removed at the end is the symmetric composition.
function damped_refinement(D, T)
    drag = 1 / 2
    bath = (frequency = drag, temperature = 0, seed = 13)
    m = 8
    ref = reduced_rk4(D, m, 512; drag)
    @test maximum(abs, ref - reduced_rk4(D, m, 256; drag)) < 1e-12
    for symmetric in (false, true)
        errors = map((8, 16, 32)) do steps
            h = 1 / steps
            st = cold(D, m, T, h; velocity_bath = bath)
            factor = symmetric ? exp(-drag * h / 2) : 1.0
            if symmetric
                for v in only(st.species).v
                    v .*= T(factor)
                end
                init!(st)
            end
            for _ = 1:steps
                step!(st)
            end
            s = cuda_electrostatic_host_snapshot(st)
            @test s.step == steps && s.time == 1
            @test s.bath_source.last_work < 0 && s.bath_source.total_work < 0
            ps = only(s.species)
            error = 0.0
            for (i, I) in enumerate(CartesianIndices(ntuple(_ -> m, D))), d = 1:D
                j = 1 + mod(sum(Tuple(I)) - D, m)
                u = Float64(ps.x[d][i]) - (I[d] - 0.5)
                v = Float64(ps.v[d][i]) / factor
                error = max(error, abs(u - ref[j, 1]), abs(v - ref[j, 2]))
            end
            return error / A
        end
        orders = (log2(errors[1] / errors[2]), log2(errors[2] / errors[3]))
        println((; D, T, symmetric, errors, orders))
        flush(stdout)
        target = symmetric ? 2.0 : 1.0
        @test all(p -> abs(p - target) < 0.15, orders)
    end
end

function thermal_population(D, T, shape, count, seed)
    n = ntuple(_ -> 4, D)
    L = ntuple(_ -> T(4), D)
    p = ParticleSet{D,T}(count; q = zero(T), m = T(2))
    fill!(p.weight, T(1 / 4))
    for d = 1:3
        fill!(p.v[d], T((d - 2) / 4))
    end
    return init!(
        cuda_electrostatic_stepper(
            n,
            L,
            resident(p);
            dt = T(1 / 8),
            shape,
            velocity_bath = (frequency = 1.5, temperature = 1 / 2, seed),
        ),
    )
end

function bath_ensemble(D, T)
    # Distinct seeds for fit and held-out ensembles. The lag-four
    # covariance uses the known continuous means at each endpoint.
    for (label, seed) in ((:fit, 311), (:held, 932))
        count = 32768
        st = thermal_population(D, T, PCS(), count, seed + D)
        for _ = 1:4
            step!(st)
        end
        v = only(cuda_electrostatic_host_snapshot(st).species).v
        for _ = 1:4
            step!(st)
        end
        s = cuda_electrostatic_host_snapshot(st)
        w = only(s.species).v
        a = exp(-1.5 / 2)
        var1, var2 = (1 - a^2) / 4, (1 - a^4) / 4
        covariance = a * var1
        peak = 0.0
        for d = 1:3
            x = Float64.(v[d]) .- a * ((d - 2) / 4)
            y = Float64.(w[d]) .- a^2 * ((d - 2) / 4)
            for (z, variance) in ((x, var1), (y, var2))
                peak = max(peak, abs(mean(z)) * sqrt(count / variance))
                peak = max(peak, abs(mean(abs2, z) / variance - 1) * sqrt(count / 2))
            end
            peak = max(
                peak,
                abs(mean(x .* y) - covariance) * sqrt(count / (var1 * var2 + covariance^2)),
            )
        end
        energy = sum(a -> sum(x -> Float64(x)^2, a), w) / 4
        defect = s.bath_source.total_work - (energy - count / 32)
        println((; D, T, label, seed = seed + D, count, peak, defect))
        flush(stdout)
        @test peak < 5
        @test abs(defect) < 64eps(Float64) * energy
    end
end

function bath_exchange(mode, dir)
    for D = 1:3, T in (Float32, Float64), shape in (NGP(), CIC(), TSC(), PCS())
        D == 1 && T === Float64 && shape isa Union{CIC,TSC} && continue
        writer = mode == "write-bath"
        st = thermal_population(D, T, shape, writer ? 257 : 0, 18 + D)
        raw = joinpath(dir, string(D, "-", T, "-", nameof(typeof(shape))))
        archive = raw * "-archive"
        if writer
            step!(st)
            step!(st)
            save_checkpoint(raw, st)
            archive_run(archive, st; rng_seed = 18 + D)
            serialize(raw * "-reference", cuda_electrostatic_host_snapshot(step!(st)))
        else
            same(x, y) = isequal(merge(x, (; runtime = nothing)), merge(y, (; runtime = nothing)))
            for (load!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
                load!(st, path)
                @test same(cuda_electrostatic_host_snapshot(st), deserialize(raw))
                @test same(
                    cuda_electrostatic_host_snapshot(step!(st)),
                    deserialize(raw * "-reference"),
                )
            end
        end
        println((; mode, D, T, shape))
        flush(stdout)
    end
end

if isempty(ARGS) || ARGS == ["--single"]
    @testset "CIC diagonal plasma oscillations" begin
        for D = 1:3, T in (Float32, Float64)
            refine(D, T, isempty(ARGS) ? (8, 32) : (1,))
        end
    end
elseif ARGS == ["--loading"]
    @testset "Uniform marker noise" begin
        for D = 1:3, T in (Float32, Float64)
            loading(D, T)
        end
    end
elseif ARGS == ["--bath"]
    @testset "Damped plasma and Ornstein-Uhlenbeck ensembles" begin
        for D = 1:3, T in (Float32, Float64)
            damped_refinement(D, T)
            bath_ensemble(D, T)
        end
    end
elseif length(ARGS) == 2 && first(ARGS) in ("write-bath", "read-bath")
    @testset "Cross-runtime Cartesian velocity baths" begin
        bath_exchange(ARGS...)
    end
elseif ARGS == ["--cost"] || ARGS == ["--bath-cost"]
    @testset "Cold plasma costs and continuation" begin
        for m in (4, 16), T in (Float32, Float64)
            bath =
                first(ARGS) == "--cost" ? nothing : (frequency = 2, temperature = 1 / 4, seed = 17)
            mktempdir(dir -> costs(m, T, dir; velocity_bath = bath))
        end
    end
elseif length(ARGS) == 2 && first(ARGS) in ("write", "read")
    @testset "Cross-runtime Cartesian continuation" begin
        exchange(ARGS...)
    end
else
    error(
        "expected no arguments, --single, --loading, --cost, --bath, --bath-cost, write/read DIR or write-bath/read-bath DIR",
    )
end
