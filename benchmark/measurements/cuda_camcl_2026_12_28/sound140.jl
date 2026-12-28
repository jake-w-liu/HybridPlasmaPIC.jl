# Cold, oblique ion sound on a nonsquare Cartesian mesh, linearized independently.
# Run with --project=. sound140.jl cpu|cartesian [32|64]
using HybridPlasmaPIC, Test
const device_run = first(ARGS) == "cartesian"
device_run || first(ARGS) == "cpu" || error("Specify cartesian or cpu")
if device_run
    import CUDA
    CUDA.functional() && CUDA.cuFFT.functional() || error("CUDA with cuFFT required")
    CUDA.allowscalar(false)
    println((; cuda = Base.pkgversion(CUDA), device = CUDA.name(CUDA.device())))
end
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)

function coupled(n, L, p::ParticleSet{2,T}, closure, h, count) where {T}
    m = HybridModel(closure)
    if device_run
        ion = ParticleSet{2,T}(
            map(dev, p.x),
            map(dev, p.v),
            dev(p.weight),
            dev(p.id),
            dev(p.tag),
            p.q,
            p.m,
        )
        s = init_camcl!(
            cuda_camcl_stepper(
                n,
                L,
                m,
                [ion];
                dt = h,
                NB = 2,
                shape = CIC(),
                B = map(dev, ntuple(j -> zeros(T, n), 3)),
                cartesian = true,
                particle_coordinates = T == Float32 ? :compensated : nothing,
            ),
        )
        for _ = 1:count
            step_camcl!(s, h; NB = 2)
        end
        state = cuda_camcl_host_snapshot(s).core
        @test state.velocity_offset == -h / 2
        @test state.time == one(T)
        return state.fields, only(state.species)
    end
    st = init_camcl!(CAMCLStepper(FourierGrid(n, L), m, CIC(), prod(n)), [p])
    for _ = 1:count
        step_camcl!(st, [p], h; NB = 2)
    end
    return st.fields, p
end

function sound(T, N, quadratic)
    n = (N, 3N ÷ 4)
    L = (T(8), T(12))
    rho, a, dp, qm = 3 / 2, 1 / 128, 3 / 8, 2 / 3
    c = sqrt(qm * dp)
    delta = Float64.(L) ./ n
    dV = prod(delta)
    K = (pi / 4, -pi / 6)
    k = hypot(K...)
    s = K ./ k
    mode(I, t) = 2pi * ((I[1] - 1 + t) / n[1] - (I[2] - 1 + t) / n[2])
    p = ParticleSet{2,T}(prod(n); q = T(2), m = T(3))
    for (i, I) in enumerate(CartesianIndices(n))
        for j = 1:2
            p.x[j][i] = (I[j] - 0.5) * delta[j]
        end
        p.weight[i] = rho * dV / 2 * (1 + a * cos(mode(I, 0.5)))
    end
    h, count = T(1 / 16), 16
    law = quadratic ? PolytropicElectrons(T(0.5), T(2), T(2)) : IsothermalElectrons(T(dp))
    f, ions = coupled(n, L, p, law, h, count)
    C = [cos(mode(I, 0.0)) for I in CartesianIndices(n)]
    S = [sin(mode(I, 0.0)) for I in CartesianIndices(n)]
    Sp = vec([sin(mode(I, 0.5)) for I in CartesianIndices(n)])
    projection(x, v) = 2sum(Float64.(x) .* v) / prod(n)
    density = projection(Float64.(f.n) .- rho, C) / (rho * a)
    pressure = projection(f.pe, C) / (dp * rho * a)
    E = ntuple(j -> projection(f.E[j], S) / (dp * a * k * s[j]), 2)
    V = ntuple(j -> projection(ions.v[j], Sp) / (a * c * s[j]), 2)
    # CIC deposits initial weights with gain G. Differentiating CIC at
    # the cell centers gives the distinct density response Q to displacement.
    mu = K .* delta ./ 2
    G = prod(cos.(mu))
    Q = sum(s[j] * 2sin(mu[j]) / delta[j] * cos(mu[3-j]) for j = 1:2)
    omega = c * sqrt(k * G * Q)
    theta = 2asin(omega * h / 2)
    predicted = G * cos(count * theta)
    predicted_v = G * omega / (c * Q) * sin((count - 0.5) * theta)
    defect = maximum(
        abs,
        (density - predicted, pressure - predicted, (E .- predicted)..., (V .- predicted_v)...),
    )
    exact = cos(k * c)
    exact_v = sin(k * c * (1 - h / 2))
    den_err = abs(density / exact - 1)
    vel_err = maximum(abs, V ./ exact_v .- 1)
    E_err = maximum(abs, E ./ exact .- 1)
    p_err = abs(pressure / exact - 1)
    pressure_law = quadratic ? Float64.(f.n) .^ 2 ./ 8 : dp .* Float64.(f.n)
    @test maximum(abs, Float64.(f.pe) .- pressure_law) < 4eps(T)
    @test abs(sum(Float64.(f.n)) * dV / (rho * prod(L)) - 1) < 16eps(T)
    @test all(v -> 0 < v < 1, V)
    @test all(e -> 0 < e < 1, E)
    @test defect < 5e-4
    println((;
        device_run,
        T,
        N,
        quadratic,
        density,
        pressure,
        E,
        V,
        predicted,
        predicted_v,
        defect,
        den_err,
        vel_err,
        E_err,
        p_err,
    ))
    return (; den_err, vel_err, E_err, p_err)
end

bits = length(ARGS) == 1 ? (64, 32) : (parse(Int, ARGS[2]),)
all(in((32, 64)), bits) || error("Specify 32 or 64")
@testset "Oblique cold ion sound" begin
    for nbits in bits, quadratic in (false, true)
        T = nbits == 32 ? Float32 : Float64
        rows = [sound(T, N, quadratic) for N in (16, 32, 64)]
        for key in keys(first(rows))
            errors = map(r -> getproperty(r, key), rows)
            orders = log2.(errors[1:2] ./ errors[2:3])
            println((; device_run, T, quadratic, key, orders))
            @test all(p -> 1.75 < p < 2.25, orders)
            @test last(errors) < 0.01
        end
        flush(stdout)
    end
end
