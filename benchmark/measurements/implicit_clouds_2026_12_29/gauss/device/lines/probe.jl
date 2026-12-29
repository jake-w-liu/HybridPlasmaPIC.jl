using HybridPlasmaPIC, LinearAlgebra
import CUDA
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
@show VERSION pathof(HybridPlasmaPIC) pathof(X) pkgversion(CUDA) BLAS.get_num_threads() Threads.nthreads()
@assert realpath(pathof(HybridPlasmaPIC)) == realpath(joinpath(pwd(), "src", "HybridPlasmaPIC.jl"))
@assert VERSION >= v"1.13" && CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
resident(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
resident(p::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(resident, p.x),
    map(resident, p.v),
    resident(p.weight),
    resident(p.id),
    resident(p.tag),
    p.q,
    p.m,
)
function problem(T, n, axis)
    p = resident(ParticleSet{length(n),T}(0; q = -1, m = 1))
    return init!(cuda_implicit_empic(n, T.(n), p; dt = 1 / 8))
end
function probe(T, n, axis, asserted)
    st = problem(T, n, axis)
    r = zeros(T, n)
    fails = misses = over = count = 0
    maxerr = 0.0
    worst = nothing
    for vector in (:E, :B)
        f = getproperty(st.fields, vector)[axis]
        fill!(f, zero(T))
        for level in T.((91, 101, 125, 251, 517, 1025, 4608, 0x1p30)), k = -6:6
            for I in CartesianIndices(r)
                transverse = I[mod1(axis + 1, length(n))]
                x = transverse == 1 ? level : zero(T)
                r[I] = transverse == 1 && I[axis] == 1 ? nextfloat(x, k) : x
            end
            peak =
                abs(Float64(nextfloat(level, k)) - Float64(level)) * pi /
                (n[axis] * sinpi(1 / n[axis]))
            copyto!(f, r)
            tol = Float64(st.configuration.constraint_atol)
            expected = peak <= tol
            measured = X._ces_scope(st) do
                fill!(st.status, 0)
                X._cpem_check!(st, st.fourier, st.fields, st.fields, 0.0, 1.0)
                CUDA.synchronize(st.stream)
                data = Array(st.status)
                @assert iszero(data[1])
                reinterpret(Float64, data[vector === :E ? 7 : 8])
            end
            count += 1
            err = abs(measured - peak) / tol
            if err > maxerr
                maxerr = err
                worst = (; vector, level, k, peak, measured, tol)
            end
            if expected != (measured <= tol)
                accepted = try
                    step!(st; dt = 0)
                    true
                catch e
                    e isa ArgumentError && occursin("constraint residual", sprint(showerror, e)) || rethrow()
                    false
                end
                @assert accepted == (measured <= tol)
                fails += 1
                misses += accepted
                over += !accepted
                if fails <= 3
                    println(
                        "wrong ",
                        (; T, n, axis, vector, level, k, peak, measured, tol, accepted),
                    )
                end
            end
        end
        fill!(f, zero(T))
    end
    println("batch ", (; T, n, axis, count, fails, misses, over, maxerr, worst))
    flush(stdout)
    asserted && @assert iszero(fails)
    return (count, fails, misses, over)
end
function main()
    totals = zeros(Int, 4)
    for T in (Float64, Float32), d = 1:3, m in (7, 9, 11, 13, 15, 17, 25, 31)
        n = ntuple(i -> i == d ? m : 3, 3)
        totals .+= probe(T, n, d, "check" in ARGS)
    end
    @show totals Sys.maxrss()
end
main()
