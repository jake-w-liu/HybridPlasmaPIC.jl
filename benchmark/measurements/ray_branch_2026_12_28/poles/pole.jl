using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, Test, LinearAlgebra
const R = HybridPlasmaPIC.Raycon
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads()
# Independent Cartesian Solovev field, high precision and the first transverse
# axis parallel to k_perp. The Frobenius norm dominates the spectral norm,
# hence the reciprocal Frobenius norm of inv(A) is a lower bound on σ_min.
function min_singular_bound(p, y)
    Rm, Z, kr, kz = BigFloat.(y)
    r0, b0, q0, e, a = BigFloat.((p.eq.r0, p.eq.b0, p.eq.q0, p.eq.elong, p.eq.iaspr))
    f = b0 * e / (2q0 * r0^2)
    br = 2f * Rm * Z / e^2
    bz = -f * (Rm^2 - r0^2 + 2Z^2 / e^2)
    bphi = b0 * r0 / Rm
    b = sqrt(br^2 + bz^2 + bphi^2)
    label2 = (((Rm^2 - r0^2) / 2)^2 + (Rm * Z / e)^2) / (a * r0^2)^2
    om = BigFloat(p.omega)
    q = BigFloat.(p.acharge) .* p.cnst.e
    n = BigFloat.(p.n0) .* (1 .- p.na .* label2) .^ p.nb
    m = BigFloat.(p.amass) .* p.cnst.mp
    oc = b .* q ./ m
    wp2 = q .^ 2 .* n ./ m ./ p.cnst.eps0
    si = wp2 ./ (oc .^ 2 .- om^2)
    S = 1 + sum(si)
    D = sum(oc .* si) / om
    P = 1 - sum(wp2) / om^2
    tor = BigFloat(p.kphi)
    c = p.cnst.c / om
    u = c * (br * kr + bphi * tor + bz * kz) / b
    v = sqrt(c^2 * (kr^2 + kz^2 + tor^2) - u^2)
    A = [u^2-S (-im*D) (-u*v); (im*D) u^2+v^2-S 0; (-u*v) 0 v^2-P]
    k = p.model == :cld2x2 ? 2 : 3
    Float64(inv(norm(inv(A[1:k, 1:k]))))
end
function setup_problem(i, model; digits = 0)
    v(k) = mod(i * sqrt(Float64(k)), 1.0)
    rounded(x) = digits == 0 ? x : round(x; sigdigits = digits)
    freq, kphi, theta, s, kr, f =
        rounded.((
            (48 + 60v(2)) * 1e6,
            36 * (v(3) - 0.5),
            2pi * v(5),
            0.05 + 0.92v(7),
            -(5 + 55v(13)),
            v(31),
        ))
    m = round(Int, 5 * (v(11) - 0.5))
    t = cmod_parameters(; model)
    p = RayconProblem(;
        t.eq,
        t.amass,
        t.acharge,
        n0 = 1e20 .* [1.0, 1 - f, 0.5 * f],
        t.na,
        t.nb,
        t.ta,
        t.tb,
        t.t0,
        model,
        freq,
        kphi,
    )
    args = (; s, theta, m, kr, kz = 0.0)
    return p, args, f
end
function sample_problem(i, model; digits = 0)
    p, args, f = setup_problem(i, model; digits)
    y = launch_ray(p; args...)
    r = integrate_ray(p, y, 0.0, 0.025; max_steps = 180)
    r.status == :conversion_event || return
    function convert()
        analyze_conversion(p, r.y[:, end], r.zdot, r.zddot)
    end
    old = Base.ScopedValues.with(convert, R._legacy_transmission_replay => true)
    is_valid(old) || return
    U = dispersion_U(p, collect(old.transmitted))
    abs(U) > 1e-5 || return
    c = convert()
    fact =
        norm(collect(old.transmitted) .- collect(old.incoming)) /
        norm(collect(old.saddle) .- collect(old.incoming))
    lower = min_singular_bound(p, old.transmitted)
    @show i model digits args p.freq p.kphi f U fact lower old.tau^2 is_valid(c)
    @test fact > 1 && lower > 10
    @test min_singular_bound(p, y) < 1e-7
    if digits == 0
        full = trace_rays(
            p;
            args...,
            sigma_span = 0.025,
            amplitude = true,
            damping = false,
            max_conversions = 1,
        )
        launches = [(a.status, isempty(a.lnP) ? 0.0 : exp(first(a.lnP))) for a in full.amplitude]
        @show length(full.rays) launches [dispersion_U(p, v.y[:, 1]) for v in full.rays]
    end
    return is_valid(c)
end
@testset "Transmitted ray must be on the dispersion surface" begin
    for (model, ind) in ((:cld2x2, (3229, 3644, 3951, 5298)), (:cld3x3, (3644, 5298))), i in ind
        @test sample_problem(i, model) === false
        for digits = 2:9
            try
                ok = sample_problem(i, model; digits)
                ok === nothing || break
            catch e
                e isa Union{DomainError,ArgumentError,ErrorException} || rethrow()
            end
        end
        flush(stdout)
    end
end
