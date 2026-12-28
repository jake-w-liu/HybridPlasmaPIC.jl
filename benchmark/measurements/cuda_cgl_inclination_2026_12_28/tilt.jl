include("../cuda_principal_pressure_2026_12_28/setup.jl")
import MPI
@assert !MPI.Initialized()


function tilted(T, dims, axis, e, r)
    n = ntuple(d -> d == axis ? 4 : 2, dims)
    ps = ParticleSet{dims,T}(prod(n))
    for (i, I) in enumerate(CartesianIndices(n))
        for j = 1:dims
            ps.x[j][i] = I[j] - 1
        end
        ps.weight[i] = I[axis] == 2 ? 2 : 1
    end
    coefficient = ldexp(one(T), e)
    law = CGLElectrons{T}(coefficient, one(T))
    tilt = ldexp(one(T), -div(e, 2))
    b = ntuple(i -> (one(T), tilt, r * tilt)[mod1(i - axis + 1, 3)], 3)
    st = init!(
        cuda_hybrid_stepper(
            n,
            T.(n),
            HybridModel(law),
            resident(ps);
            dt = T(1 / 64),
            B = map(y -> resident(fill(y, n)), b),
            shape = NGP(),
        ),
    )
    state = cuda_hybrid_host_snapshot(st)
    # For this four-point mode the odd derivative at zero is π/4 times
    # the difference between the two neighboring diagonal stresses.
    # Construct the full projected tensor at 2048-bit precision.
    theory = setprecision(2048) do
        u = BigFloat.(b)
        m = sqrt(sum(abs2, u))
        longitudinal = (u[axis] / m)^2
        pressure(a) =
            BigFloat(coefficient) * a * m * (1 - longitudinal) + BigFloat(a)^3 * longitudinal / m^2
        T(BigFloat(pi) / 4 * (pressure(2) - pressure(1)))
    end
    observed = state.fields.gradp[axis][1]
    println((; T, dims, axis, e, r, theory, observed, policy = state.policy))
    flush(stdout)
    return isapprox(observed, theory; rtol = 16eps(T), atol = 0)
end

@testset "Projected diagonal force" begin
    for T in (Float32, Float64), dims = 1:3, axis = 1:dims
        for e in (60, T === Float32 ? 124 : 1020), r in (0, -2)
            @test tilted(T, dims, axis, e, r)
        end
    end
end
