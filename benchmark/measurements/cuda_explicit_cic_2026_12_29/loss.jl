include("common.jl")
function markers(T, n::NTuple{D}, x, weight, q) where {D}
    p = ParticleSet{D,T}(1; q = T(q), m = one(T))
    p.x[1][1] = T(x)
    p.weight[1] = weight
    p.id[1] = q > 0 ? 1 : 2
    to_device(p)
end
function exercise(T, n::NTuple{D}, sum, shape = CIC()) where {D}
    dx, x, w =
        T === Float64 ? (0x1p100, 0x1p-1000, 0x1p970) :
        (Float32(2)^40, Float32(2)^(-120), Float32(2)^100)
    L = ntuple(d -> T(n[d] * (d == 1 ? dx : one(T))), D)
    rows = [markers(T, n, x, w, 1), markers(T, n, 0, w, -1)]
    target = T(Rational{BigInt}(w) * Rational{BigInt}(x) / Rational{BigInt}(dx)^2)
    @assert iszero(x / dx) && isfinite(target) && target > floatmin(T)
    st = cuda_electrostatic_stepper(n, L, rows; shape, dt = T(1 / 8), charge_sum = sum)
    try
        init!(st)
        s = cuda_electrostatic_host_snapshot(st)
        println((;
            T,
            n,
            sum,
            shape,
            dx,
            x,
            w,
            target,
            got = s.fields.rho[2],
            rho_max = maximum(abs, s.fields.rho),
        ))
        mktempdir() do dir
            raw = joinpath(dir, "raw")
            save_checkpoint(raw, st)
            load_checkpoint!(st, raw)
            @assert isequal(s, cuda_electrostatic_host_snapshot(st))
        end
        println("replayed")
    catch e
        println((; T, n, sum, failed = sprint(showerror, e)))
    end
    flush(stdout)
end
for (T, n, sum) in (
    (Float64, (8,), nothing),
    (Float32, (8,), nothing),
    (Float32, (8,), :signed_bins),
    (Float64, (8,), :signed_bins),
    (Float64, (8, 3), nothing),
    (Float32, (8, 2, 2), :signed_bins),
)
    exercise(T, n, sum)
end
include("primitive.jl")
