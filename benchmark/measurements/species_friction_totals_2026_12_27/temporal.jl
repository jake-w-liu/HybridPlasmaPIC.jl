# From the checkout root, run with either checkout's Julia project.
using HybridPlasmaPIC, LinearAlgebra
BLAS.set_num_threads(1)

# Unit charge densities with q = (1,2), m = (1,4) in zero magnetic
# field. The uniform drifts have Δ' = -3ηΔ/2 and p' = ηΔ² for γ = 2.
function temporal(T, steps)
    grid = FourierGrid((8,), (T(8),))
    η = T(1 / 4)
    st = HybridStepper(grid, HybridModel(TransportElectrons(T(2)); η), CIC(), 0)
    ions = [ParticleSet{1,T}(8; q, m = q^2) for q in (1, 2)]
    fill!(st.fields.pe, T(1 / 8))
    for ps in ions
        ps.x[1] .= 0:7
        fill!(ps.weight, inv(ps.q))
        fill!(ps.v[2], ps.q == 1 ? T(1 / 4) : T(-1 / 4))
    end
    init!(st, ions)
    h = T(1 / steps)
    @assert h <= recommended_dt(st)
    for _ = 1:steps
        step!(st, ions, h)
    end
    # Velocities are half a step behind the pressure.
    v, u = map(ps -> Float64(ps.v[2][1]), ions)
    momentum = abs(v + 2u + 1 / 4)
    drift = abs(v - u - 0.5 * exp(-3 / 8 * (1 - Float64(h) / 2)))
    pressure = abs(Float64(st.fields.pe[1]) - (1 / 8 - expm1(-3 / 4) / 12))
    println((; T, steps, momentum, drift, pressure, limit = recommended_dt(st)))
    @assert momentum <= 16eps(T)
    return drift, pressure
end

println((; VERSION, Sys.CPU_NAME, threads = Threads.nthreads()))
for T in (Float32, Float64)
    errs = [temporal(T, n) for n in (8, 16, 32, 64)]
    # Check orders before the single-precision noise floor.
    for i = 1:(T === Float32 ? 2 : 3)
        order = log2.(errs[i] ./ errs[i+1])
        println((; T, pair = i, order))
        @assert all(p -> 1.5 < p < 2.6, order)
    end
end
