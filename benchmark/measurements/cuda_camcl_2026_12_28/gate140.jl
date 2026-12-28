# Public CAM-CL science check. The oracle uses only the equations in DERIVATION.md.
# Run with --project=. gate140.jl (cartesian|cpu|legacy) [all|wave|drift] [D] [bits]
using HybridPlasmaPIC, Test
const backend = get(ARGS, 1, "cartesian")
const suite = get(ARGS, 2, "all")
backend in ("cartesian", "cpu", "legacy") || error("Specify cartesian, cpu or legacy")
suite in ("all", "wave", "drift") || error("Specify all, wave or drift")
if backend != "cpu"
    import CUDA
    CUDA.functional() && CUDA.cuFFT.functional() || error("A CUDA GPU and cuFFT are required")
    CUDA.allowscalar(false)
    println((; backend, cuda = Base.pkgversion(CUDA), device = CUDA.name(CUDA.device())))
end

device(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function seed(n, p::ParticleSet{D,T}, B, h, nb, shape, law) where {D,T}
    model = HybridModel(law)
    L = T.(n)
    if backend == "cpu"
        st = CAMCLStepper(FourierGrid(n, L), model, shape, prod(n))
        foreach(copyto!, st.fields.B, B)
        return init_camcl!(st, [p]), p
    end
    ions = ParticleSet{D,T}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
    extra =
        backend == "legacy" ? (;) :
        (; cartesian = true, particle_coordinates = T == Float32 && D == 3 ? :compensated : nothing)
    st = cuda_camcl_stepper(
        n,
        L,
        model,
        [ions];
        dt = h,
        NB = nb,
        shape,
        B = map(device, B),
        extra...,
    )
    return init_camcl!(st), ions
end

function advance!(st, p, h, nb)
    if backend == "cpu"
        step_camcl!(st, [p], h; NB = nb)
    else
        step_camcl!(st, h; NB = nb)
    end
end

function sample(st, p)
    if backend == "cpu"
        return (;
            f = st.fields,
            p,
            lead = st.Blead,
            lag = st.Blag,
            live = st.cl_live[],
            t = st.time[],
            count = st.step[],
            step = st.last_dt[],
        )
    end
    s = cuda_camcl_host_snapshot(st)
    c, r = s.core, s.receipt
    @test isequal(c.fields.B, s.pair.output)
    @test c.velocity_offset == -c.last_dt / 2
    @test c.velocity_phase == :integer_fields_half_velocity
    @test r.sub_dt == c.last_dt / r.subcycles
    @test r.amplitude == peak(s.pair.lead)
    @test r.drift == peak(map((a, b) -> a .- b, s.pair.lead, s.pair.lag))
    return (;
        f = c.fields,
        p = only(c.species),
        lead = s.pair.lead,
        lag = s.pair.lag,
        live = r.live,
        t = c.time,
        count = c.step,
        step = c.last_dt,
        receipt = r,
        opening = s.opening,
    )
end

# Right-handed (e1,e2,K/|K|), with nonzero K on each available axis.
function helix(D, harmonic)
    n = ntuple(_ -> 8, D)
    signvec = ntuple(j -> j > D ? 0 : (j == 2 ? -1 : 1), 3)
    e1 = D == 1 ? (0.0, 1.0, 0.0) : (1.0, 1.0, 0.0) ./ sqrt(2)
    e2 = D < 3 ? (0.0, 0.0, 1.0) : (-1.0, 1.0, 2.0) ./ sqrt(6)
    k = (pi / 4) * harmonic * sqrt(D)
    mode = [
        cispi(harmonic * sum(signvec[j] * (I[j] - 1) for j = 1:D) / 4) for I in CartesianIndices(n)
    ]
    return (; n, signvec, e1, e2, k, mode)
end

function vectorfield(g, z)
    a = z .* g.mode
    ntuple(j -> g.e1[j] .* real.(a) .+ g.e2[j] .* imag.(a), 3)
end

function particles(g, T, v)
    D = length(g.n)
    p = ParticleSet{D,T}(prod(g.n); q = T(2), m = T(3))
    p.weight .= T(3 / 4)
    for (i, I) in enumerate(CartesianIndices(g.n))
        for d = 1:D
            p.x[d][i] = I[d] - 1
        end
        for j = 1:3
            p.v[j][i] = v[j][i]
        end
    end
    return p
end

peak(v) = maximum(a -> maximum(abs, a), v)
# RMS length of full three-vector errors, divided by the wave amplitude.
function rel(v, ref, a)
    sqrt(sum(sum(abs2, Float64.(vec(x)) .- vec(y)) for (x, y) in zip(v, ref)) / length(v[1])) /
    abs(a)
end
function guidefield(g, z, guide)
    b = vectorfield(g, z)
    ntuple(j -> b[j] .+ guide * g.signvec[j], 3)
end

function wave(T, D, branch, count)
    g = helix(D, 1)
    A, rho, qm = 1 / 8, 3 / 2, 2 / 3
    b0 = (1.0, 5 / 8, 1 / 2)[D]
    B0, k = b0 * sqrt(D), g.k
    H, M = B0 * k^2 / rho, qm * B0^2 * k^2 / rho
    root(a) = (a + branch * sqrt(a^2 + 4M)) / 2
    omega = root(H)
    u0 = qm * B0 * k * A / (rho * omega)
    p = particles(g, T, vectorfield(g, u0))
    B = map(x -> T.(x), guidefield(g, A, b0))
    h, nb = T(1 / count), 2
    shape = backend == "legacy" ? CIC() : NGP()
    law = D == 2 ? PolytropicElectrons(T(1 / 2), T(2), T(2)) : IsothermalElectrons(T(1 / 4))
    st, ions = seed(g.n, p, B, h, nb, shape, law)
    for _ = 1:count
        advance!(st, ions, h, nb)
    end
    s = sample(st, ions)
    @test (s.t, s.count, s.step) == (one(T), count, h)
    @test s.live
    if backend != "cpu"
        @test s.receipt.bootstrap == :persistent
        @test s.receipt.subcycles == nb
    end
    f = s.f
    phase = cis(omega)
    b = guidefield(g, A * phase, b0)
    u = vectorfield(g, u0 * cis(omega * (1 - Float64(h) / 2)))
    electric = vectorfield(g, im * (omega / k) * A * phase)
    field_err = rel(f.B, b, A)
    velocity_err = rel(s.p.v, u, u0)
    electric_err = rel(f.E, electric, A * omega / k)
    current_err = rel(f.J, vectorfield(g, -k * A * phase), k * A)
    # Project on the positive spatial Fourier mode and retain the sign of its rotation.
    z = sum((g.e1[j] + im * g.e2[j]) * sum(conj.(g.mode) .* Float64.(f.B[j])) for j = 1:3)
    frequency = angle(z)
    phase_err = abs(frequency / omega - 1)
    wrong_field =
        minimum(rel(f.B, guidefield(g, A * cis(w), b0), A) for w in (-omega, root(-H), root(0.0)))
    wrong_velocity = rel(s.p.v, vectorfield(g, u0 * phase), u0)
    density_err = maximum(abs, Float64.(f.n) .- rho) / rho
    pressure = D == 2 ? (rho / 2)^2 / 2 : rho / 4
    pressure_err = maximum(abs, Float64.(f.pe) .- pressure) / pressure
    displacement = vectorfield(g, u0 * (phase - 1) / (im * omega))
    max_disp = pos_err = 0.0
    for (i, I) in enumerate(CartesianIndices(g.n)), d = 1:D
        dx = rem(Float64(s.p.x[d][i]) - (I[d] - 1), 8.0, RoundNearest)
        max_disp = max(max_disp, abs(dx))
        pos_err = max(pos_err, abs(dx - displacement[d][i]) / abs(u0))
    end
    @test max_disp < 0.4
    @test max(density_err, pressure_err) < 128eps(T)
    @test wrong_field > 0.075
    @test wrong_velocity > 5velocity_err
    @test wrong_velocity > 0.15 * abs(omega * h)
    drift = peak(map((x, y) -> x .- y, s.lead, s.lag)) / A
    result = (; field_err, velocity_err, electric_err, current_err, phase_err, pos_err, drift)
    println((;
        backend,
        D,
        T,
        count,
        branch,
        omega,
        frequency,
        wrong_field,
        wrong_velocity,
        result...,
    ))
    return result
end

function convergence(T, D, branch)
    rows = [wave(T, D, branch, n) for n in (8, 16, 32)]
    for key in (:field_err, :velocity_err)
        e = map(r -> getproperty(r, key), rows)
        orders = log2.(e[1:2] ./ e[2:3])
        println((; backend, D, T, branch, key, orders))
        @test all(o -> 1.75 < o < 2.25, orders)
    end
    r = last(rows)
    @test max(r.field_err, r.velocity_err, r.electric_err, r.current_err, r.phase_err, r.pos_err) <
          0.001
end

# Exact finite-step formula for a force-free helical field advected by uniform U.
# No magnetic guide field or ion currents transverse to U are needed.
function driftcheck(T, D, nb)
    g = helix(D, 3)
    A = 1 / 32
    h = T(13 / (16D))
    U = ntuple(j -> fill(T(g.signvec[j]), g.n), 3)
    p = particles(g, T, U)
    B = map(x -> T.(x), vectorfield(g, A))
    shape = backend == "legacy" ? CIC() : (CIC(), TSC(), PCS())[D]
    st, ions = seed(g.n, p, B, h, nb, shape, IsothermalElectrons(zero(T)))
    nu = 3pi / 4 * D * Float64(h / nb)
    theta, ratio = 2asin(nu / 2), sqrt(1 - (nu / 2)^2)
    C, S = cos(nb * theta), sin(nb * theta)
    a, b = A, A
    reset = false
    for step = 1:2
        if reset
            a = b = (a + b) / 2
        end
        opening = (a, b)
        a, b = C * a - im * S * b / ratio, C * b - im * S * ratio * a
        expected = (vectorfield(g, a), vectorfield(g, b), vectorfield(g, (a + b) / 2))
        drift = peak(vectorfield(g, a - b))
        amplitude = peak(expected[1])
        advance!(st, ions, h, nb)
        s = sample(st, ions)
        tol = 256eps(T)
        pair_err = maximum(rel(obs, ref, A) for (obs, ref) in zip((s.lead, s.lag, s.f.B), expected))
        measured = peak(map((x, y) -> x .- y, s.lead, s.lag))
        @test pair_err < tol
        @test abs(measured - drift) / A < tol
        @test rel(s.p.v, U, 1.0) < tol
        @test s.live == (drift <= 0.1amplitude)
        @test (s.count, s.step) == (step, h)
        if backend != "cpu"
            @test s.receipt.bootstrap == (step == 1 ? :initial : reset ? :copy_drift : :persistent)
            @test s.receipt.subcycles == nb
            @test rel(s.opening.lead, vectorfield(g, opening[1]), A) < tol
            @test rel(s.opening.lag, vectorfield(g, opening[2]), A) < tol
        end
        reset = drift > 0.1amplitude
        if step == 1
            @test nb == 2 ? drift / amplitude > 0.2 : drift / amplitude < 0.03
        end
        println((;
            backend,
            D,
            T,
            nb,
            step,
            relative_drift = drift / amplitude,
            measured = measured / amplitude,
            pair_err,
            reset,
        ))
    end
end

dims = length(ARGS) >= 3 ? (parse(Int, ARGS[3]),) : backend == "legacy" ? (1,) : (1, 2, 3)
bits = length(ARGS) >= 4 ? (parse(Int, ARGS[4]),) : backend == "legacy" ? (64,) : (64, 32)
all(in(1:3), dims) && all(in((32, 64)), bits) || error("Invalid D or bits")
backend == "legacy" && (dims != (1,) || bits != (64,)) && error("Legacy is D1 Float64 only")
@testset "CAM-CL analytic waves and persistent magnetic pair" begin
    for D in dims, nbits in bits
        T = nbits == 32 ? Float32 : Float64
        if suite in ("all", "wave")
            @testset "Coupled D$D $T $branch" for branch in (-1, 1)
                convergence(T, D, branch)
            end
        end
        if suite in ("all", "drift")
            @testset "Helical advection D$D $T $nb" for nb in (2, 8)
                driftcheck(T, D, nb)
            end
        end
        flush(stdout)
    end
end
