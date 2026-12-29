include("base.jl")
using Random
function exact_modes(st, z, raw)
    w = st.work
    B = BigFloat
    k = B(st.g.kvec[1][2])
    h = B(w.h)
    P(x) = (circshift(B.(x), 1) .- circshift(B.(x), -1)) ./ (sqrt(B(3)) * k)
    p0, p1 = P(w.old.rho_n), P(w.endpoint.rho_np1)
    current = sum(B, raw) / 3
    opening = sum(B, w.old.E[1]) / 3
    et = sum(B, z[19:21]) / 3 .+ p1
    jt = current .+ (p0 .- p1) ./ h
    before = Float64.(opening .+ p0)
    after = Float64.(opening .- h * current .+ p1)
    pair = Float64.((B.(before) .- B.(after)) ./ h)
    expected = Float64.(jt)
    for i in eachindex(expected)
        adj =
            jt[i] > expected[i] ? nextfloat(expected[i]) :
            jt[i] < expected[i] ? prevfloat(expected[i]) : expected[i]
        pair[i] == adj && (expected[i] = pair[i])
    end
    return Float64.(et), expected, jt
end
@testset "Three nodes, both current signs, direct 256-bit projection" begin
    rng = Xoshiro(188)
    st, ps, h = varying(Float64, (3,), 14, 1, 1, :slow, 12, false, 12)
    H._implicit_em_stage!(st, ps, h)
    w = st.work
    z = copy(w.z)
    nchecks = 0
    for i = 1:1024
        w.h = ldexp(0.5 + rand(rng), rand(rng, -4:4))
        w.old.E[1] .= randn(rng, 3)
        w.old.rho_n .= randn(rng, 3)
        w.endpoint.rho_np1 .= 8192 .* randn(rng, 3)
        w.endpoint.Jraw[1] .= 4096 .* randn(rng, 3)
        z[19:21] .= 8192 .* randn(rng, 3)
        # Calculate the corresponding physical source and require the
        # independent analytic answer even if the transform seed differs.
        expectedE, expectedJ, trueJ = exact_modes(st, z, w.endpoint.Jraw[1])
        w.endpoint.J[1] .= Float64.(trueJ)
        w.endpoint.E[1] .= z[19:21]
        H._implicit_em_single_mode(w) || continue
        nchecks += 1
        H._implicit_em_longitudinal!(w, st.g, z)
        @test w.endpoint.E[1] == expectedE
        @test w.endpoint.J[1] == expectedJ
        raw = copy(w.endpoint.J[1])
        z[19:21] .*= -1
        H._implicit_em_longitudinal!(w, st.g, z)
        @test raw == w.endpoint.J[1]
    end
    @show nchecks
    @test nchecks >= 1000
end
