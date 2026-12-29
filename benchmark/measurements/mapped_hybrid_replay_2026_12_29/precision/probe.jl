using HybridPlasmaPIC, LinearAlgebra, Serialization, Test
BLAS.set_num_threads(1)
const H = HybridPlasmaPIC
println("Julia ", VERSION, " threads ", Threads.nthreads(), " BLAS ", BLAS.get_num_threads())
println(pathof(H))
function forcefree(T, turns; tracer = false)
    mesh = PeriodicShearGrid(FourierGrid((3, 3, 3), T.((1, 3, 2))); amplitude = 1 / 4)
    main = ParticleSet{3,T}(27)
    velocity = (T(turns), zero(T), T(-2turns))
    load_sheared_uniform!(main, mesh; number_density = 1, velocity = tracer ? (0, 0, 0) : velocity)
    owners = [main]
    if tracer
        guest = ParticleSet{3,T}(1)
        guest.weight[1] = zero(T)
        for d = 1:3
            guest.x[d][1] = T((1 / 4, 3 / 8, 7 / 8)[d])
            guest.v[d][1] = velocity[d]
        end
        push!(owners, guest)
    end
    st = init!(ShearedPeriodicHybridPIC(mesh, owners; Te = 0, B0 = (0, 0, 0)))
    return st
end
function drift(T, turns; tracer = false)
    st = forcefree(T, turns; tracer)
    seed = map(copy, last(st.owners).x)
    original = copy(st.fields.n)
    step!(st, st.owners, one(T))
    motion = maximum(maximum(abs, x .- y) for (x, y) in zip(seed, last(st.owners).x))
    ddensity = maximum(abs, st.fields.n .- original)
    return (; T, turns, tracer, motion, ddensity)
end
function divergence(T)
    n = (5, 5, 3)
    g = ToroidalGrid(ldexp(one(T), precision(T) + 4), 5, n...; T)
    z = zeros(T, n)
    field = [T(315) / g.r[I[1]] for I in CartesianIndices(n)]
    got = metric_divergence(g, field, z, z)[2:5, 1, 1]
    exact = T[BigFloat(field[i, 1, 1]) / (BigFloat(g.R0) + g.r[i]) for i = 2:5]
    return (; T, got, exact, ratio = got ./ exact)
end
for T in (Float32, Float64)
    println(divergence(T))
    for v in (1, -1, ldexp(one(T), precision(T)), -ldexp(one(T), precision(T))),
        tracer in (true, false)

        println(drift(T, v; tracer))
    end
end
include("clock.jl")
include("cost.jl")
