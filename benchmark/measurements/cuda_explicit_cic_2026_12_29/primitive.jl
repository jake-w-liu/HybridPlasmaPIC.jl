for T in (Float32, Float64), sign in (-1, 1)
    dx, x, w =
        T === Float64 ? (0x1p100, 0x1p-1000, 0x1p970) :
        (Float32(2)^40, Float32(2)^(-120), Float32(2)^100)
    g = FourierGrid((8,), (8dx,))
    row = ParticleSet{1,T}(1)
    row.x[1][1] = sign * x
    p = to_device(row)
    i = sign > 0 ? 2 : 8
    f = zeros(T, 8)
    f[i] = w
    charge = gpu(zeros(T, 8))
    output = gpu(zeros(T, 1))
    deposit_scalar!(charge, p, gpu(T[w]), g, CIC())
    gather_scalar!(output, gpu(f), p, g, CIC())
    expected = T(Rational{BigInt}(x) * Rational{BigInt}(w) / Rational{BigInt}(dx))
    println((; T, sign, deposit = Array(charge)[i], gather = only(Array(output)), expected))
    flush(stdout)
end
