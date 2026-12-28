using HybridPlasmaPIC, LinearAlgebra
using HybridPlasmaPIC.Raycon
const R = HybridPlasmaPIC.Raycon
const species = (:amass, :acharge, :n0, :na, :nb, :t0, :ta, :tb)
function replacecase(p; ns = 3, kw...)
    ss = (; (f => getproperty(p, f)[1:ns] for f in species)...)
    RayconProblem(; p.cnst, p.eq, p.freq, p.kphi, p.model, ss..., kw...)
end
function emptyrow()
    p = cmod_parameters()
    z = -0.05
    r = first(
        r for r = 0.71:0.001:0.8 if
        2pi * (stix_elements(p, r, z).omc[end] / (2pi)) == stix_elements(p, r, z).omc[end]
    )
    freq = stix_elements(p, r, z).omc[end] / (2pi)
    plus = replacecase(p; freq, n0 = [p.n0[1:2]; 0.0])
    minus = replacecase(p; freq, ns = 2)
    s0 = stix_elements(minus, r, z)
    s1 = stix_elements(plus, r, z)
    println(
        "zero density ",
        (;
            r,
            z,
            freq,
            omega = plus.omega,
            detuning = plus.omega - s1.omc[3],
            before = (s1.S, s1.D, s1.P),
            expected = (s0.S, s0.D, s0.P),
        ),
    )
    try
        println(
            "dispersion ",
            dispersion_U(minus, [r, z, -30.0, 0.0]),
            " ",
            dispersion_U(plus, [r, z, -30.0, 0.0]),
        )
    catch e
        println("error ", repr(e))
    end
    flush(stdout)
end
# Independent determinant in SI. Rotate along k_perp and form explicit
# 2x2 or 3x3 matrix. Multiply determinant by product of detunings.
function crossing(p, x)
    r, z, kr, kz = x
    b0, r0, q0, elong, iaspr = p.eq.b0, p.eq.r0, p.eq.q0, p.eq.elong, p.eq.iaspr
    s2 = (((r^2 - r0^2) / 2)^2 + (r * z / elong)^2) / (iaspr * r0^2)^2
    f = b0 * elong / (2q0 * r0^2)
    bvec = [2f * r * z / elong^2, b0 * r0 / r, -f * (r^2 - r0^2 + 2z^2 / elong^2)]
    b = norm(bvec)
    q = p.acharge .* p.cnst.e
    m = p.amass .* p.cnst.mp
    w = p.omega
    wc = q .* b ./ m
    density = p.n0 .* (1 .- p.na .* s2) .^ p.nb
    w2 = density .* q .^ 2 ./ (m .* p.cnst.eps0)
    si = w2 ./ (wc .^ 2 .- w^2)
    S = 1 + sum(si)
    D = sum(si .* wc ./ w)
    P = 1 - sum(w2) / w^2
    N = [kr, p.kphi, kz] .* (p.cnst.c / w)
    para = dot(N, bvec) / b
    perp = norm(cross(N, bvec)) / b
    A = ComplexF64[para^2-S -im*D -para*perp; im*D dot(N, N)-S 0; -para*perp 0 perp^2-P]
    M = p.model == :cld3x3 ? A : A[1:2, 1:2]
    modes = eigvals(Hermitian(M))
    return (; value = real(det(M)) * prod((wc / w) .^ 2 .- 1), res = minimum(abs, modes), s2)
end
function investigate()
    for model in (:cld2x2, :cld3x3), theta in (2.0, 4.3)
        p = cmod_parameters(; model, kphi = 1.0)
        for rtol in (1e-5, 1e-6, 1e-7, 1e-8, 1e-9)
            launch = (;
                s = 0.67,
                theta,
                kr = -31.5,
                kz = 0.0,
                sigma_span = 0.018,
                max_conversions = 1,
                rtol,
                atol = rtol / 10,
            )
            tr = trace_rays(p; launch..., amplitude = true)
            println((;
                model,
                theta,
                rtol,
                events = length(tr.conversions),
                status = map(w -> w.status, tr.amplitude),
                absorption = map(w -> isempty(w.dep) ? 0 : sum(w.dep[:, end]), tr.amplitude),
            ))
            isempty(tr.conversions) && continue
            cv = tr.conversions[1].conversion
            inc = collect(cv.incoming)
            d = collect(cv.saddle) - inc
            factor = dot(collect(cv.transmitted) - inc, d) / sum(abs2, d)
            println((;
                factor,
                cv.tau,
                power = cv.tau^2,
                incres = crossing(p, inc).res,
                outres = crossing(p, cv.transmitted).res,
            ))
            for (i, j) in ((-0.05, 0.05), (0.05, 1.0), (1.0, 5.0), (5.0, 12.0))
                roots = Float64[]
                F(t) = crossing(p, inc .+ t .* d).value
                a = i
                for t in range(i, j, length = 250)
                    if F(a) * F(t) < 0
                        l, h = a, t
                        for _ = 1:50
                            m = (l + h) / 2
                            if signbit(F(l)) == signbit(F(m))
                                l = m
                            else
                                h = m
                            end
                        end
                        push!(roots, (l + h) / 2)
                    end
                    a = t
                end
                isempty(roots) || println(
                    "line roots ",
                    roots,
                    " residuals ",
                    map(t -> crossing(p, inc .+ t .* d).res, roots),
                )
            end
            flush(stdout)
        end
    end
end
emptyrow()
investigate()
