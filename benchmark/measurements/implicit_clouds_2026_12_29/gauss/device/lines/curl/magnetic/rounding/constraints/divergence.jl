using HybridPlasmaPIC, LinearAlgebra
import CUDA
@assert CUDA.functional() && CUDA.cuFFT.functional()
@assert VERSION >= v"1.13" && BLAS.get_num_threads() == 1 && Threads.nthreads() == 1
CUDA.allowscalar(false)
@show VERSION pkgversion(CUDA) pathof(HybridPlasmaPIC)
cu(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
cu(p::ParticleSet{D,T}) where {D,T} =
    ParticleSet{D,T}(map(cu, p.x), map(cu, p.v), cu(p.weight), cu(p.id), cu(p.tag), p.q, p.m)
snap = cuda_implicit_em_host_snapshot
mag(a) = Float64(maximum(abs, a) / eps())
function derivative(a, k, d)
    z = BigFloat.(a)
    shift = ntuple(i -> Int(i == d), ndims(a))
    return (circshift(z, map(-, shift)) .- circshift(z, shift)) .*
           (BigFloat(Array(k[d])[2]) / sqrt(BigFloat(3)))
end
function line(j, offset)
    # Starting (+3j,-3j,0), then the opposite. A full-turn negative
    # marker cancels the other midpoint currents, leaving Jraw=0.
    p = ParticleSet{1,Float64}(2; q = 1, m = 0x1p79)
    m = ParticleSet{1,Float64}(2; q = -1, m = 0x1p79)
    p.weight .= m.weight .= [3j, 2j]
    p.x[1] .= mod.([0, 2] .+ offset, 3)
    m.x[1] .= mod.([1, 2] .+ offset, 3)
    p.v[1] .= [1.0, 0.0]
    m.v[1] .= [-1.0, 3.0]
    st = cuda_implicit_empic((3,), (3.0,), [cu(p), cu(m)]; dt = 1, max_iterations = 2)
    try
        init!(st)
    catch ex
        ex isa ArgumentError && occursin("constraint residual", ex.msg) || rethrow()
        return :initrefuse
    end
    a = snap(st)
    @assert a.fields.rho == circshift([3j, -3j, 0], offset)
    d(x) = derivative(x, st.g.k, 1)
    g0 = mag(d(a.fields.E[1]) .- a.fields.rho)
    if g0 > 256
        @assert isequal(snap(step!(st; dt = 0)), a)
        return (; kind = :gauss, j, offset, g0, e0 = a.fields.E[1])
    end
    try
        step!(st)
    catch ex
        ex isa ArgumentError || rethrow()
        @assert isequal(snap(st), a)
        return :steprefuse
    end
    b = snap(st)
    @assert b.fields.rho == -a.fields.rho && all(iszero, b.fields.Jraw[1])
    g = mag(d(b.fields.E[1]) .- b.fields.rho)
    r = mag(d(b.fields.J[1]) .+ b.fields.rho .- a.fields.rho)
    if max(g, r) > 256
        @assert isequal(snap(step!(st; dt = 0)), b)
        return (;
            kind = g > 256 ? :gauss1 : :continuity,
            j,
            offset,
            g0,
            g,
            r,
            reported = (b.latest.gauss / eps(), b.latest.continuity / eps()),
            e0 = a.fields.E[1],
            J = b.fields.J[1],
        )
    end
    :ok
end
function plane(a, q, profile)
    L = (3.0, Float64(q))
    p = ParticleSet{2,Float64}(0; q = 0, m = 1)
    f = ((2, -1, -1), (0, 1, -1), (1, 0, 0))[profile]
    w = [Float64(a) * f[mod1(i + j - 1, 3)] for i = 1:3, j = 1:3]
    B = (3 .* w, -q .* w, zeros(3, 3))
    st = cuda_implicit_empic((3, 3), L, cu(p); B = map(cu, B), dt = 0x1p-40, c = 1.0)
    try
        init!(st)
    catch ex
        ex isa ArgumentError && occursin("constraint residual", ex.msg) || rethrow()
        return :initrefuse
    end
    b = snap(st)
    d = mag(derivative(b.fields.B[1], st.g.k, 1) .+ derivative(b.fields.B[2], st.g.k, 2))
    d <= 256 && return :ok
    @assert isequal(snap(step!(st; dt = 0)), b)
    return (; kind = :divB, a, q, profile, d, bx = b.fields.B[1], by = b.fields.B[2])
end
function survey()
    facts = Dict{Symbol,Int}()
    function note(r)
        label = r isa Symbol ? r : r.kind
        facts[label] = get(facts, label, 0) + 1
        if r isa NamedTuple && facts[label] == 1
            @show r
            flush(stdout)
        end
    end
    for offset in (0, 1, 2),
        j in (
            96,
            91,
            69,
            68,
            107,
            112,
            206,
            238,
            252,
            65,
            71,
            124,
            136,
            138,
            142,
            145,
            83,
            108,
            113,
            123,
            128,
            256,
            512,
            1024,
            150,
            170,
            180,
            225,
            500,
        )

        note(line(j, offset))
    end
    @show facts
    flush(stdout)
    empty!(facts)
    for q in (9, 5, 7, 11, 13, 15, 17, 19, 21, 31),
        a in (32, 64, 128, 256, 512, 1024),
        profile = 1:3

        note(plane(a, q, profile))
    end
    @show facts
end
setprecision(survey, BigFloat, 384)
