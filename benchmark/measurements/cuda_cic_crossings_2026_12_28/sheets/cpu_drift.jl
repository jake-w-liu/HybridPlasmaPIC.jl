include("trajectory.jl")
using FFTW
FFTW.set_num_threads(1)
println((;
    VERSION,
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
    fftw = FFTW.get_num_threads(),
    package = pathof(HybridPlasmaPIC),
))
function drift_experiment(shape, pair, N)
    T = Float32
    m = 128
    g = FourierGrid((m,), (T(8),))
    dt = T(1 / N)
    data = fullrows(Val(1), T, :classical, m, 0.5, pair)
    b = pair ? 0 : 1
    function setup()
        rows = deepcopy(data)
        return init_espic!(ElectrostaticPIC(g, rows; shape, background_charge = b), rows), rows
    end
    ref = particles(1, :classical, m, nameof(typeof(shape)); pair, N)
    a, default = setup()
    for _ = 1:N
        step_espic!(a, default, dt)
    end
    z = ntuple(_ -> zeros(T, m), 3)
    for r in default
        gather_vector!(z, a.E, r, g, shape)
        r.v[1] .+= r.q .* z[1] .* (dt / 2)
    end
    function endpoint(carry)
        st, rows = setup()
        tails = [zeros(m) for r in rows]
        function kick!()
            for r in rows
                gather_vector!(z, st.E, r, g, shape)
                r.v[1] .+= r.q .* z[1] .* (dt / 2)
            end
        end
        for _ = 1:N
            kick!()
            for (r, tail) in zip(rows, tails), i = 1:m
                x = r.x[1][i]
                v = r.v[1][i]
                if carry
                    exact = mod(Float64(x) + Float64(dt) * v + tail[i], SIDE)
                    converted = T(exact)
                    r.x[1][i] = isone(converted / SIDE) ? zero(T) : converted
                    tail[i] = exact - converted
                else
                    r.x[1][i] = mod(x + dt * v, T(8))
                end
            end
            init_espic!(st, rows)
            kick!()
        end
        return rows
    end
    plain = endpoint(false)
    comp = endpoint(true)
    errors(rows) = measured(rows, nothing, m, 0.5, ref).errors[1:2]
    println((;
        shape,
        pair,
        N,
        public_errors = errors(default),
        plain = errors(plain),
        comp = errors(comp),
    ))
    for (p, r) in zip(plain, default)
        @test p.x == r.x
        @test p.v == r.v
    end
    @test maximum(errors(comp)) < 6e-5
    @test errors(comp)[1] < errors(plain)[1]
end
@testset "D1 Float32 at 128 cells per side" begin
    for shape in (CIC(), TSC()), pair in (false, true), N in (64, 128, 256)
        drift_experiment(shape, pair, N)
    end
end
