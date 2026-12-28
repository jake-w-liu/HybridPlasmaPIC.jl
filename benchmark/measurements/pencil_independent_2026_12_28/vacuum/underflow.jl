include("verify.jl")
function small_t(T, build)
    c = T(2)^(T == Float32 ? -120 : -990)
    for q in (T == Float32 ? (20, 29, 40) : (50, 84, 100))
        h = T(2)^(-q)
        st = build(ParticleSet{3,T}[]; c)
        st.work.h = h
        inverse = HybridPlasmaPIC._implicit_pic_right_preconditioner(st)
        n = length(parent(st.fields.rho_n))
        input = zeros(T, 6n)
        want = zeros(T, n)
        for i = 1:n
            angle = 2mod(i - 1, 3) / 3
            input[n+i] = T(cospi(angle)) / h
            want[i] = T(sinpi(angle)) * st.g.kvec[1][2] / 2
        end
        out = mul!(similar(input), inverse, input)
        err = maximum(abs, out[5n+1:end] - want)
        if rank == 0
            println((; T, c, h, t = inverse.t[1][2], ratio = inverse.ratio, err))
            flush(stdout)
        end
    end
end
for T in (Float32, Float64)
    g = distributed_fourier_grid((3, 5, 5), T.((3, 5, 5)); process_grid = (ranks, 1))
    build(ps; kwargs...) = distributed_implicit_empic(g, ps; kwargs...)
    small_t(T, build)
end
MPI.Barrier(MPI.COMM_WORLD)
