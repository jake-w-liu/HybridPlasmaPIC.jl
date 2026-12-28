dev91(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
dev91(p::ParticleSet{1,Float64}) = ParticleSet{1,Float64}(
    map(dev91, p.x),
    map(dev91, p.v),
    dev91(p.weight),
    dev91(p.id),
    dev91(p.tag),
    p.q,
    p.m,
)
snap91(s) = cuda_hybrid_host_snapshot(s)
function ions91(
    n;
    weights = ones(n),
    x = Float64.(0:n-1),
    v = ntuple(_ -> zeros(n), 3),
    q = 1.0,
    m = 1.0,
)
    p = ParticleSet{1,Float64}(n; q, m)
    p.x[1] .= x
    p.weight .= weights
    foreach(copyto!, p.v, v)
    p
end
function build91(
    law,
    n;
    p = ions91(n),
    coeff = (;),
    B = (ones(n), zeros(n), zeros(n)),
    dt = 1 / 128,
    L = Float64(n),
    kw...,
)
    return cuda_hybrid_stepper(
        (n,),
        (L,),
        HybridModel(law; coeff...),
        p isa AbstractVector ? dev91.(p) : dev91(p);
        B = map(dev91, B),
        dt,
        kw...,
    )
end
function probe91(label, f)
    try
        result = f()
        println(label, " ", result)
        flush(stdout)
        return result
    catch e
        println(label, " throws ", sprint(showerror, e))
        flush(stdout)
        return false
    end
end
