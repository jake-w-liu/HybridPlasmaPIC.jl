# Run in a project with this checkout and CUDA, outside MPI. Pass --cost
# separately on one GPU with no concurrent device jobs for synchronized costs.
using HybridPlasmaPIC, Test
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() || error("an NVIDIA device and cuFFT are required")
CUDA.allowscalar(false)
const CU = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
const K1, K2, ALPHA = 1 / 8, 1 / 64, 1 / 32

function initial(n, length, waves, markers)
    ions = ParticleSet{1,Float64}(n * markers; m = 1024)
    ions.x[1] .= repeat((0:(n-1)) .* (length / n); inner = markers)
    fill!(ions.weight, length / (n * markers))
    p = [1 + cospi(2 * waves * j / n) / 4 for j = 0:n-1]
    b = map(v -> fill(v, n), (1.0, 2.0, 2.0))
    return (; ions, p, b)
end

function make_model(spitzer)
    settings = (; κ_parallel = K1, κ_perpendicular = K2, electron_mass = 1.0, alpha = ALPHA)
    closure =
        spitzer ?
        FieldAlignedSpitzerConductingElectrons(2.0; settings..., reference_temperature = 1.0) :
        FieldAlignedFluxLimitedConductingElectrons(2.0; settings...)
    return HybridModel(closure)
end

function initialize(inputs, model, L, h, NB = 1)
    (; ions, p, b) = inputs
    resident = ParticleSet{1,Float64}(
        map(device, ions.x),
        map(device, ions.v),
        device(ions.weight),
        device(ions.id),
        device(ions.tag),
        ions.q,
        ions.m,
    )
    return init!(
        cuda_hybrid_stepper(
            (length(p),),
            (L,),
            model,
            resident;
            dt = h,
            NB,
            shape = NGP(),
            B = map(device, b),
            pe = device(p),
        ),
    )
end

# Independent pointwise derivative of a full 3D vector flux when p
# depends only on x. Qsat is proportional to p^(3/2) at n = 1.
function continuum(n, spitzer)
    phase = 2 .* collect(0:n-1) ./ n
    p = 1 .+ cospi.(phase) ./ 4
    g = -sinpi.(phase) ./ 4
    g2 = -cospi.(phase) ./ 4
    a = (K1 + 8K2) / 9
    b = 2(K1 - K2) / 9
    power = spitzer ? 2.5 : 0.0
    sigma = p .^ power
    ratio = sqrt(a^2 + 2b^2) .* sigma .* abs.(g) ./ (ALPHA .* p .^ 1.5)
    return a .* sigma .* (g2 .+ (power .+ 1.5 .* ratio) .* g .^ 2 ./ p) ./ (1 .+ ratio) .^ 2
end

function space(n, spitzer)
    L = 2π
    inputs = initial(n, L, 1, 1)
    st = initialize(inputs, make_model(spitzer), L, 1 / n^2)
    rate = CU._ch_scope(st) do
        h = st.work.adiabatic.rates[1]
        CU._cx_heat!(st, h, device(inputs.p), device(ones(n)), st.fields.B)
        Array(h)
    end
    @test abs(sum(rate)) < 1e-12
    @test sum(rate ./ inputs.p) > 0
    error = rate - continuum(n, spitzer)
    rms = sqrt(sum(abs2, error) / n)
    println((; n, spitzer, rms, maximum_error = maximum(abs, error)))
    return rms
end

# At one fixed grid form the two spectral matrices from their real
# trigonometric sums. Integrate its semi-discrete equations separately.
function temporal(spitzer)
    n = 8
    inputs = initial(n, 8.0, 1, 1)
    model = make_model(spitzer)
    D = [-2sum((2π * j / n) * sinpi(2j * (i - k) / n) for j = 1:3) / n for i = 1:n, k = 1:n]
    N = [π * (-1)^(i - k) / n for i = 1:n, k = 1:n]
    a = (K1 + 8K2) / 9
    b = 2(K1 - K2) / 9
    function slope(p)
        d, e = D * p, N * p
        sigma = spitzer ? p .^ 2.5 : ones(n)
        norm = sqrt.((a * a + 2b * b) .* d .^ 2 .+ (a * e) .^ 2)
        gain = sigma ./ (1 .+ sigma .* norm ./ (ALPHA .* p .^ 1.5))
        return D * (a .* gain .* d) - N * (a .* gain .* e)
    end
    h = 1.0
    function reference(count)
        dt = h / count
        p = copy(inputs.p)
        for _ = 1:count
            k1 = slope(p)
            k2 = slope(p + (dt / 2) * k1)
            k3 = slope(p + (dt / 2) * k2)
            k4 = slope(p + dt * k3)
            p += dt / 6 * (k1 + 2k2 + 2k3 + k4)
        end
        return p
    end
    target = reference(1024)
    @test maximum(abs, target - reference(512)) < 1e-13
    # A full first step primes backwards with a half electric update
    # and then applies the centered Boris rotation. For zero initial
    # velocity the magnetic part vanishes and the carried velocity is
    # h E/(2m). The pressure changes by compression as well as heat.
    velocity = -(h / (2inputs.ions.m)) .* (D * inputs.p)
    function coupled_rate(state)
        y, z, p = eachcol(state)
        uy, uz = D * z, -(D * y)
        ey, ez = velocity .* z - uz, uy - velocity .* y
        d, e = D * p, N * p
        projection = inv.(1 .+ y .^ 2 .+ z .^ 2)
        axial = K2 .+ (K1 - K2) .* projection
        norm2 = K2^2 .+ (K1^2 - K2^2) .* projection
        magnitude = sqrt.(norm2 .* d .^ 2 .+ (axial .* e) .^ 2)
        sigma = spitzer ? p .^ 2.5 : ones(n)
        gain = axial .* sigma ./ (1 .+ sigma .* magnitude ./ (ALPHA .* p .^ 1.5))
        heat = D * (gain .* d) - N * (gain .* e)
        @test abs(sum(heat)) < 1e-12
        return hcat(D * ez, -(D * ey), heat - velocity .* d - 2p .* (D * velocity))
    end
    function coupled(count)
        dt = h / count
        state = hcat(inputs.b[2], inputs.b[3], inputs.p)
        for _ = 1:count
            k1 = coupled_rate(state)
            k2 = coupled_rate(state + (dt / 2) * k1)
            k3 = coupled_rate(state + (dt / 2) * k2)
            k4 = coupled_rate(state + dt * k3)
            state += (dt / 6) * (k1 + 2k2 + 2k3 + k4)
        end
        return state
    end
    errors = map((1, 2, 4, 8)) do NB
        st = initialize(inputs, model, 8.0, h, NB)
        # Test frozen conduction against the conduction-only oracle.
        p = CU._ch_scope(st) do
            f = st.candidate
            CU._cx_evolve_pressure!(st, f.B, f.pe, st.fields.opening, h)
            Array(f.pe)
        end
        # Keep the whole-step comparison with the appropriate advection,
        # compression and evolving magnetic direction in all four stages.
        state = cuda_hybrid_host_snapshot(step!(st))
        @test maximum(abs, state.opening.ui[1] - velocity) < 1e-13
        answer = coupled(NB)
        observed = hcat(state.fields.B[2], state.fields.B[3], state.fields.pe)
        discrepancy = maximum(abs, observed - answer)
        @test discrepancy < 2e-12
        @test abs(sum(state.fields.pe) - sum(answer[:, 3])) < 1e-12
        @test maximum(abs, state.fields.pe - p) > 1e-4
        println((; spitzer, NB, discrepancy, pressure_change = sum(state.fields.pe) - n))
        error = maximum(abs, p - target)
        @test maximum(abs, p - reference(NB)) < 2e-12
        @test abs(sum(p) - n) < 1e-12
        @test maximum(abs, p - inputs.p) > 1e-3
        return error
    end
    orders = log2.(collect(errors[1:end-1]) ./ collect(errors[2:end]))
    println((; spitzer, errors, orders))
    @test all(3.7 .< orders .< 4.5)
end

function cost(n, spitzer, directory)
    L = Float64(n)
    dt = 1 / 64
    model = make_model(spitzer)
    inputs = initial(n, L, n ÷ 8, 4)
    setup() = initialize(inputs, model, L, dt)
    function sample(f, op, trial)
        m = CUDA.@timed f()
        println((; n, spitzer, op, trial, m.time, m.cpu_bytes, m.gpu_bytes, peak = Sys.maxrss()))
        return m.value
    end
    st = setup()
    for trial = 1:5
        st = sample(setup, :setup, trial)
    end
    step!(st)
    for k = 1:9
        sample(() -> step!(st), :step, k)
    end
    a = cuda_hybrid_host_snapshot(st)
    serial = HybridStepper(FourierGrid((n,), (L,)), model, NGP(), 0)
    ps = [deepcopy(inputs.ions)]
    foreach(copyto!, serial.fields.B, inputs.b)
    copyto!(serial.fields.pe, inputs.p)
    init!(serial, ps)
    for _ = 1:10
        step!(serial, ps, dt; NB = 1)
    end
    difference(x, y) = maximum(abs, x - y)
    fields(s) = (s.pe, s.B..., s.E..., s.J..., s.ui..., s.n)
    particles(s) = (s.x..., s.v...)
    error = max(
        maximum(map(difference, fields(a.fields), fields(serial.fields))),
        maximum(map(difference, particles(only(a.species)), particles(only(ps)))),
    )
    println((; n, spitzer, error))
    @test error < 2e-10
    @test a.step == 10
    dest = setup()
    raw, archive = joinpath(directory, "raw"), joinpath(directory, "archive")
    for (op, f) in (
        (:diagnose, () -> cuda_hybrid_host_diagnostics(st)),
        (:save, () -> save_checkpoint(raw, st)),
        (:load, () -> load_checkpoint!(dest, raw)),
        (:archive, () -> archive_run(archive, st; rng_seed = 0)),
        (:resume, () -> load_archive!(dest, archive)),
    )
        for k = 0:3
            sample(f, op, k)
        end
        op in (:load, :resume) && @test isequal(a, cuda_hybrid_host_snapshot(dest))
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
        println((; n, spitzer, direction, bytes, calls))
    end
    flush(stdout)
end

println((; julia = VERSION, cuda = Base.pkgversion(CUDA), gpu = CUDA.name(CUDA.device())))
if isempty(ARGS)
    @testset "Tilted capped heat, Spitzer $spitzer" for spitzer in (false, true)
        rms = [space(n, spitzer) for n in (32, 64, 128, 256, 512)]
        orders = log2.(rms[1:end-1] ./ rms[2:end])
        println((; spitzer, spatial_orders = orders))
        # At a turning point of the temperature, |p'| limits the
        # differentiability of the flux. Resolve the rate in RMS.
        @test all(1.3 .< orders .< 1.7)
        temporal(spitzer)
    end
elseif ARGS == ["--cost"]
    @testset "Ten coupled intervals with the harmonic cap" begin
        for n in (32, 1024), spitzer in (false, true)
            mktempdir(dir -> cost(n, spitzer, dir))
        end
    end
else
    error("use --cost or no arguments")
end
