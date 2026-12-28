include("verify.jl")
using Test, Random
const g = FourierGrid((3,), (3.0f0,))
function unbalanced(mode, axis)
    n = 16384
    T = Float32
    e, i = ps = [ParticleSet{1,T}(n + 1; q, m = 1) for q in (-1, 1)]
    i.id .+= n + 1
    e.weight[1] = 2^24
    i.weight[n+1] = 2^24
    e.v[axis] .= i.v[axis] .= 1
    step = 1.0f0 / 32
    if mode == :implicit
        st = init!(ImplicitEMPICStepper(g, CIC(), ps; c = 1), ps)
        step!(st, ps, step)
        E, J = st.fields.E, st.fields.J
    else
        constructor = mode == :general ? EMPIC : EMPIC1D
        st = init_empic!(constructor(g, ps; c = 1), ps)
        step_empic!(st, ps, step)
        E, J = mode == :general ? (st.E, st.J) : ((st.Ex, st.Ey), (st.Jx, st.Jy))
    end
    maxE = maximum(a -> maximum(abs, a), E)
    maxJ = maximum(a -> maximum(abs, a), J)
    @show (; mode, axis, maxE, maxJ)
    get(ENV, "HPIC_MODE", "old") == "old" || @assert maxJ == maxE == 0
end
for mode in (:general, :planar, :implicit), axis in (1, 2)
    try
        unbalanced(mode, axis)
    catch e
        @show mode, axis
        get(ENV, "HPIC_MODE", "old") == "old" || rethrow()
        showerror(stdout, e)
        println()
    end
end
