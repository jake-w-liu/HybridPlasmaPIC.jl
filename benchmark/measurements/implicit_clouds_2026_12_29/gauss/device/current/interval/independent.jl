using HybridPlasmaPIC, LinearAlgebra
import CUDA
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
@show VERSION precision(BigFloat) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC) pathof(X) pkgversion(
    CUDA,
) BLAS.get_num_threads() Threads.nthreads()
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
function stream(
    speed,
    amplitude;
    sign = 1,
    variable_dt = false,
    n = 9,
    dx = 1 / 32,
    shift = 2,
    base = 1.0,
)
    rows = [
        ParticleSet{1,Float64}(count; q, m = 0x1p79) for
        (count, q) in ((n, sign), (1, sign), (1, -sign))
    ]
    rows[1].x[1] .= (0:(n-1)) .* dx
    rows[1].weight .= dx
    rows[1].v[1] .= speed
    for j = 2:3
        rows[j].x[1][1] = (shift - 1) * dx
        rows[j].weight[1] = amplitude * eps() * dx
    end
    rows[2].v[1][1] = dx
    E = ntuple(d -> resident(fill(d == 1 ? sign * speed * base : 0.0, n)), 3)
    return init!(
        cuda_implicit_empic(
            (n,),
            (n * dx,),
            resident.(rows);
            dt = 1,
            variable_dt,
            mobile = (true, true, false),
            background_charge = -sign,
            E,
        ),
    )
end

# The integrated particle kick for the tested fields cannot exceed
# 256/2^79 < 64eps(). The stream completes full turns, the smaller
# charge moves exactly one node, and no magnetic or transverse term
# contributes. Check every sample before comparing constraints.
function odd_matrix(n, dx)
    [
        i == j ? BigFloat(0) : big(pi) * (-1)^abs(i - j) / (n * dx * sinpi(BigFloat(i - j) / n)) for
        i = 1:n, j = 1:n
    ]
end
function inspect(n, dx, D, speed, amp, shift, base)
    st = stream(speed, amp; n, dx, shift, base)
    result = :passed
    try
        step!(st)
    catch e
        e isa ArgumentError || rethrow()
        if occursin("Maxwell residual", e.msg)
            result = :maxwell
        elseif occursin("constraint residual", e.msg)
            result = :constraint
        else
            rethrow()
        end
    end
    f, o = result == :passed ? (st.fields, st.opening) : (st.candidate, st.fields)
    X._ces_scope(st) do
        J = Array(f.J[1])
        E = Array(f.E[1])
        rho = Array(f.rho)
        origin = Array(o.E[1])
        @assert all(iszero, Array(o.rho)) && all(==(base * speed), origin)
        @assert maximum(abs, E) <= 256
        @assert all(a -> all(iszero, Array(a)), (f.B..., f.J[2:3]..., f.E[2:3]...))
        change = zeros(n)
        change[shift] = -amp * eps()
        change[mod1(shift + 1, n)] = amp * eps()
        @assert change == rho
        p = BigFloat.(change)
        j = BigFloat.(J)
        e = BigFloat.(E)
        r = maximum(abs, p + D * (j .- j[1])) / eps()
        g = maximum(abs, D * (e .- e[1]) - p) / eps()
        Q = Rational{BigInt}
        a = maximum(abs, Q.(E) .- Q.(origin) .+ Q.(J)) / Q(eps())
        # The implementation preserves the rounded Maxwell row as well as checking exact operands.
        rounded = maximum(abs, (E .- origin) .+ J) / eps()
        exact_agrees = (result == :passed) == (a <= 64 && max(r, g) <= 256)
        @assert exact_agrees
        ideal = max(a, rounded) > 64 ? :maxwell : max(r, g) > 256 ? :constraint : :passed
        # Evaluate the uncentered receipt to classify the original
        # decision. No solver value enters the three independent tests.
        fill!(st.status, 0)
        X._cpem_check!(st, st.fourier, o, f, 1.0, 1.0)
        raw = collect(reinterpret(Float64, Array(st.status)))[4:9] ./ eps()
        rescued = (result == :passed && raw[end] > 256)
        return (; result, ideal, rescued, rounded, r = Float64(r), g = Float64(g), a = Float64(a))
    end
end
function suite()
    decisions = Dict{Tuple{Symbol,Symbol},Int}()
    rescued = 0
    count = 0
    worst = 0.0
    worst_exact = 0.0
    worst_rounded = 0.0
    min_other = Inf
    for n in (3, 5, 7, 9, 11, 13)
        dx = 1 / 32
        D = odd_matrix(n, dx)
        for r in (6, 5, 7, 4, 8),
            shift in (1, 2, 3),
            u in (1, 2, 3, 4, 5, 7, 9, 13, 16, 17, 19, 21, 27, 37, 59, 94),
            base in (1.0, 0.5)

            speed = 2 * n * dx * 2.0^r
            amp = u * eps(speed) / dx / eps()
            a = inspect(n, dx, D, speed, amp, shift, base)
            key = (a.result, a.ideal)
            count += 1
            rescued += a.rescued
            if a.result == :passed
                worst = max(worst, a.r, a.g)
            end
            if a.result == :maxwell
                worst_exact = max(worst_exact, a.a)
                worst_rounded = max(worst_rounded, a.rounded)
                min_other = min(min_other, max(a.r, a.g))
            end
            decisions[key] = get(decisions, key, 0) + 1
            if a.result != a.ideal && decisions[key] <= 4
                println((; n, r, shift, u, base, speed, amp, a))
            end
        end
        println((; n, count, rescued, worst, worst_exact, worst_rounded, min_other, decisions))
        flush(stdout)
        GC.gc(true)
        CUDA.reclaim()
    end
    @assert count == 2880
    @assert all(k -> k[1] == k[2], keys(decisions))
end
suite()
