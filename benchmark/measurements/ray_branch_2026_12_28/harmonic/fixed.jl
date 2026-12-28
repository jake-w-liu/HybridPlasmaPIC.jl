using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, LinearAlgebra, Test
const R = HybridPlasmaPIC.Raycon
function ode(p, y)
    core = R._disp_core(p, y[1:4]...; need1st = true)
    du = core.dU_vec
    # Aligned perpendicular axis. The first row gives E_b = -i (a-U) / D E_n.
    st = core.st
    a = core.Np^2 - st.S - core.U
    projection = (st.D - a)^2 / (st.D^2 + a^2)
    vt = sqrt(2000st.T[3] * p.cnst.e / (p.amass[3] * p.cnst.mp))
    omega = st.omc[3]
    kvt = abs(core.kp) * vt
    @assert iszero(exp(-((p.omega - omega) / kvt)^2))
    @assert iszero(exp(-(p.omega / kvt)^2))
    arg = (p.omega - 2omega) / kvt
    loss =
        2sqrt(pi) *
        abs(du[1]) *
        (st.omp2[3] / kvt) *
        (vt / omega)^2 *
        (core.kn^2 + core.kb^2) *
        projection *
        exp(-arg^2)
    return [du[4], du[5], -du[2], -du[3], loss]
end
function fixed(n)
    c = cmod_parameters()
    p = RayconProblem(;
        eq = c.eq,
        amass = [1 / 1836, 2.0, 3.0],
        acharge = [-1.0, 1.0, 1.0],
        n0 = [1e20, 9.9e19, 1e18],
        na = fill(0.9, 3),
        nb = ones(3),
        t0 = [0.0, 0.0, 0.003],
        ta = fill(0.9, 3),
        tb = ones(3),
        freq = 8.044655022533296e7,
        kphi = 0.4396366496055082,
    )
    y = [0.6701294738788204, -0.13538267476799803, -1.0614586148222853, 38.703852746963, 0.0]
    h = 0.001 / n
    for i = 1:n
        k1 = ode(p, y)
        k2 = ode(p, y .+ 0.5h .* k1)
        k3 = ode(p, y .+ 0.5h .* k2)
        k4 = ode(p, y .+ h .* k3)
        y = y .+ h / 6 .* (k1 .+ 2 .* (k2 .+ k3) .+ k4)
    end
    loss = -expm1(-y[5])
    println((; n, loss, residual = dispersion_U(p, y[1:4])))
    return loss
end
@testset "Tritium fixed RK4 optical depth" begin
    raw = map(fixed, (256, 512, 1024, 2048))
    q = ntuple(i -> raw[i+1] + (raw[i+1] - raw[i]) / 15, 3)
    @show raw q
    @test maximum(raw[2:end]) - minimum(raw[2:end]) < 2e-9
    @test maximum(abs.(collect(raw) .- 0.9932033787768694)) < 1e-8
    @test maximum(q) - minimum(q) < 2e-9
    @test abs(last(q) - 0.9932033787768694) < 1e-8
end
flush(stdout)
