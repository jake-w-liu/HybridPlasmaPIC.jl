include("verify.jl")
using Random, Statistics
const T = Float32
const DT = T(1 / 32)
function plasma(g, n; bigfirst = true, x = 0, direction = 2, ionized = false)
    D = length(g.n)
    e, i = [ParticleSet{D,T}(n + 1; q, m = 1) for q in (-1, 1)]
    e.id .= 1:n+1
    i.id .= n + 1 .+ (1:n+1)
    e.weight .= 1
    e.weight[1] = 2^24
    i.weight .= bigfirst ? reverse(e.weight) : e.weight
    e.x[1] .= i.x[1] .= x
    e.v[direction] .= i.v[direction] .= 1
    return [e, i]
end
function checkEM(g, n, shape; ordered = false, direction = 2)
    ps = plasma(g, n; bigfirst = !ordered, direction)
    @assert sum(Int64, ps[1].weight) == sum(Int64, ps[2].weight)
    st = init!(
        PairedEMPICStepper(
            g,
            ps;
            pair_rate = 32,
            pair_weight = 1,
            pair_capacity = 2,
            velocity = (0, 1, 0),
            c = 1,
            shape,
        ),
    )
    @assert all(iszero, st.inner.E) && iszero(st.inner.rho_n)
    step!(st, DT)
    maxJ = maximum(a -> maximum(abs, a), st.inner.J)
    maxE = maximum(a -> maximum(abs, a), st.inner.E)
    @show (g.n, n, shape, ordered, direction, st.born, maxJ, maxE)
    @assert st.born == 1
    if maxJ == 0 && maxE == 0
        step!(st, DT)
        @assert st.born == 2 && all(iszero, st.inner.J) && all(iszero, st.inner.E)
    end
    return maxJ, maxE
end
function checkES(g, n, shape; ordered = false)
    ps = plasma(g, n; bigfirst = !ordered)
    st = init!(
        IonizingElectrostaticPIC(
            g,
            ps;
            neutral_inventory = 0,
            cross_section = 0,
            E_iz = 1,
            rng = Xoshiro(2),
            shape,
        ),
        ps,
    )
    maxE = maximum(a -> maximum(abs, a), st.inner.E)
    maxρ = maximum(abs, st.inner.ne)
    step!(st, ps, DT)
    @show (g.n, n, shape, ordered, maxρ, maxE, maximum(abs, ps[1].v[1]))
    return maxρ, maxE
end
g = FourierGrid((3,), (3.0f0,))
for (n, ordered) in ((2, false), (16384, true), (16384, false), (32768, false))
    checkEM(g, n, CIC(); ordered)
    checkES(g, n, CIC(); ordered)
end
for shape in (NGP(), TSC(), PCS())
    checkEM(g, 32768, shape)
    checkES(g, 32768, shape)
end
@show Sys.maxrss()
