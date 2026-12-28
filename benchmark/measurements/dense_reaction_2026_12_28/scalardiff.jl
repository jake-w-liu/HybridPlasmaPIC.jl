include("verify.jl")
include("sdif.jl")
using Random, LinearAlgebra, Statistics, Serialization
BLAS.set_num_threads(1)
HybridPlasmaPIC.FFTW.set_num_threads(1)
checking = get(ENV, "HPIC_SCALAR", "before") == "after"
function dense(mode, component, shape, signed)
    grid = FourierGrid((3,), (3.0f0,))
    n = 16384
    T = Float32
    if !signed
        e, i = [ParticleSet{1,T}(n + 1; q, m = 1) for q in (-1, 1)]
        i.id .+= n + 1
        e.weight[1] = 2^24
        i.weight[n+1] = 2^24
        e.v[component] .= i.v[component] .= 1
        model = mode(grid, n + 1; c = 1, mi = 1, mobile = true, shape)
        init_empic!(model, e, i)
        initial = copy(model.rho_n)
        step_empic!(model, e, i, T(1 / 32))
    else
        e = ParticleSet{1,T}(3; q = -1, m = 1)
        e.weight .= (2^24, 1, -2^24)
        e.v[component] .= 1
        model = mode(grid, 3; c = 1, shape, n0 = 0)
        init_empic!(model, e)
        initial = copy(model.rho_n)
        step_empic!(model, e, T(1 / 32))
    end
    E, J = mode == EMPIC ? (model.E, model.J) : ((model.Ex, model.Ey), (model.Jx, model.Jy))
    maxE, maxJ = maximum(a -> maximum(abs, a), E), maximum(a -> maximum(abs, a), J)
    jtotal = sum(J[component])
    @show (; mode, component, shape, signed, initial, maxE, maxJ, jtotal)
    if checking
        if !signed
            @assert iszero(initial) && maxE == maxJ == 0
        else
            @assert jtotal ≈ -1
        end
    end
end
for mode in (EMPIC, EMPIC1D), component in (1, 2), shape in (CIC(), NGP()), signed in (false, true)
    dense(mode, component, shape, signed)
end
flush(stdout)
function ordinary(mode, T)
    rng = Xoshiro(544)
    n = 16384
    g = FourierGrid((128,), (T(128),))
    ps = [ParticleSet{1,T}(n; q, m = (q == 1 ? 4 : 1)) for q in (-1, 1)]
    for p in ps
        rand!(rng, p.x[1])
        p.x[1] .*= T(128)
        for v in p.v
            randn!(rng, v)
        end
        p.weight .= T(128 / n)
    end
    model = init_empic!(mode(g, n; c = 1, mi = 4, mobile = true, n_sub = 2), ps...)
    dt = T(1 / 128)
    step_empic!(model, ps..., dt)
    GC.gc()
    samples = map(1:7) do k
        trial = @timed step_empic!(model, ps..., dt)
        (1e3trial.time, trial.bytes)
    end
    id = join((mode, T), "_")
    @show (; id, ms = median(first.(samples)), bytes = median(last.(samples)), rss = Sys.maxrss())
    arrays =
        mode == EMPIC ? (model.E, model.B, model.Jraw, model.J) :
        ((model.Ex, model.Ey), (model.Bz,), (model.Jx, model.Jy))
    saved = (arrays, model.rho_n, model.rho_np1, map(p -> (p.x, p.v), ps))
    file = joinpath(@__DIR__, "old", id * ".cmp")
    if checking
        old = deserialize(file)
        @show (;
            eq = isequal(saved, old),
            differences = scalar_count(saved, old),
            field_error = scalar_difference(first(saved), first(old)),
            particle_error = scalar_difference(last(saved), last(old)),
        )
        serialize(joinpath(@__DIR__, "trial", id * ".cmp"), saved)
    else
        serialize(file, saved)
    end
end
for mode in (EMPIC, EMPIC1D), T in (Float32, Float64)
    ordinary(mode, T)
end
