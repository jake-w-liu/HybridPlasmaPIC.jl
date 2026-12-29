include("sheet.jl")
println((; VERSION, threads = Threads.nthreads(), blas = BLAS.get_num_threads()))
function tangent(D, m, N, A)
    z = particles(D, :classical, m, :TSC; A, N, pair = true)
    chi = sinc(2 / m) * cospi(1 / m)^(2D - 2)
    phase = 2asin(sqrt(chi) / (2N))
    X = sin(N * phase) / (N * sin(phase))
    V = cos(N * phase)
    basis = cospi.((2 * (0:m-1) .+ D) ./ m)
    # Charge antisymmetric displacement and velocity.
    x = (z.x[1, 1:m] - z.x[1, m+1:end]) / (2A)
    v = (z.v[1, 1:m] - z.v[1, m+1:end]) / (2A)
    return max(maximum(abs, x - X * basis), maximum(abs, v - V * basis))
end
function mixed(D, case, m, shape)
    e = particles(D, case, m, shape; pair = true)
    p = particles(D, case, m, shape; pair = true, charge = 1)
    @test e.x == p.x && e.v == p.v && e.u == p.u
    @test e.rho == -p.rho && e.E == -p.E
    @test abs(sum(e.rho)) < 1e-12
    @test abs(dot(e.rho, e.E)) < 1e-12
    @test maximum(abs, vec(sum(e.u, dims = 2)) ./ (2m) - stream(D, case)) < 2e-14
    @test maximum(abs, e.E) > 1e-3
    if case !== :classical
        @test maximum(sum(abs2, e.v, dims = 1)) < 1
    end
    e32 = particles(D, case, m, shape; pair = true, T = Float32)
    @test maximum(err(e32, e)) < 6e-5
    println((;
        D,
        case,
        m,
        shape,
        transverse_momentum_error = maximum(abs, vec(sum(e.u, dims = 2)) ./ (2m) - stream(D, case)),
        e32 = err(e32, e),
    ))
end
function diagnostic(D, case, m, shifts, shape, ref, N)
    e = particles(D, case, m, shape, shifts; N)
    e32 = particles(D, case, m, shape, shifts; T = Float32, N)
    @test maximum(err(e32, e)) < 6e-5
    return (err(e, ref), err(e32, ref))
end
function mesh(D, case, Ms, N)
    shifts = case === :classical ? CENTER : NODE
    errors = map(Ms) do m
        ref = exact(D, case, m, shifts)
        low = continuum(sheet(D, case, m, shifts))
        @test maximum(err(ref, low)) * AMP < 1e-12
        diagnostic(D, case, m, shifts, :TSC, ref, N)
    end
    for (k, T) in enumerate((Float64, Float32))
        e = getindex.(errors, k)
        p = order.(e[1:end-1], e[2:end])
        println((; D, case, N, shifts, T, Ms, p, e))
        @test all(within, p)
    end
end
@testset "TSC mesh and charge-sign controls" begin
    for D = 1:3
        for case in CASES
            mesh(D, case, case === :classical ? (8, 16, 32, 64, 128) : OTHERS, 128)
            for shape in (:CIC, :TSC)
                mixed(D, case, D == 1 ? 128 : 16, shape)
            end
        end
        m = 16
        ts = map(a -> tangent(D, m, 128, a), (2.0^-13, 2.0^-14, 2.0^-15))
        println((; D, m, tangent = ts))
        @test last(ts) < 1e-4
        @test last(ts) < first(ts)
    end
    println((; maxrss = Int(Sys.maxrss())))
end
