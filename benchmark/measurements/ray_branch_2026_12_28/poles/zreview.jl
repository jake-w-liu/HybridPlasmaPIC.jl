using HybridPlasmaPIC
@assert realpath(pathof(HybridPlasmaPIC)) == realpath(joinpath(pwd(), "src", "HybridPlasmaPIC.jl"))
module Pole
include(joinpath(@__DIR__, "pole.jl"))
end
using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, Test, LinearAlgebra
const R = HybridPlasmaPIC.Raycon
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads()
function test_grid(N, model)
    accepted = 0
    valid = 0
    bad = 0
    same = 0
    cross = 0
    maxU = 0.0
    tpl = cmod_parameters(; model)
    for i = 1:N
        v(k) = mod(i * sqrt(Float64(k)), 1.0)
        f = v(31)
        settings = (;
            freq = (48 + 60v(2)) * 1e6,
            kphi = 36 * (v(3) - 0.5),
            theta = 2pi * v(5),
            s = 0.05 + 0.92v(7),
            m = round(Int, 5 * (v(11) - 0.5)),
            kr = -(5 + 55v(13)),
            f,
        )
        (; freq, kphi, theta, s, m, kr, f) = settings
        p = RayconProblem(;
            tpl.eq,
            tpl.amass,
            tpl.acharge,
            n0 = 1e20 .* [1.0, 1 - f, 0.5 * f],
            tpl.na,
            tpl.nb,
            tpl.ta,
            tpl.tb,
            tpl.t0,
            model,
            freq,
            kphi,
        )
        y = try
            launch_ray(p; s, theta, m, kr, kz = 0.0)
        catch e
            e isa Union{DomainError,ArgumentError,ErrorException} || rethrow()
            continue
        end
        r = integrate_ray(p, y, 0.0, 0.025; max_steps = 180)
        r.status == :conversion_event || continue
        accepted += 1
        c = try
            analyze_conversion(p, r.y[:, end], r.zdot, r.zddot)
        catch e
            e isa Union{DomainError,ArgumentError,ErrorException} || rethrow()
            continue
        end
        is_valid(c) || continue
        valid += 1
        A, B = (R._disp_core(p, y...) for y in (c.incoming, c.transmitted))
        zerocross = any((A.st.omc .- p.omega) .* (B.st.omc .- p.omega) .<= 0)
        nextval(C) = sort(eigvals(Hermitian(C.DD)), by = abs)[2]
        λ1, λ2 = nextval(A), nextval(B)
        maxU = max(abs(B.U), maxU)
        info = (;
            i,
            settings,
            y,
            incoming = c.incoming,
            transmitted = c.transmitted,
            c.saddle,
            sigma = last(r.sigma),
            u1 = A.U,
            u2 = B.U,
            λ1,
            λ2,
            c.tau,
            detuning = (1 .- B.st.omc ./ p.omega),
        )
        if zerocross
            cross += 1
            cross <= 6 && println("pole ", info)
        end
        if λ1 * λ2 > 0 && !zerocross
            same += 1
            same <= 6 && println("same ", info)
        end
        if abs(B.U) > 1e-8
            bad += 1
            bad <= 12 && println("bad ", info)
        end
        valid % 100 == 0 && flush(stdout)
    end
    @show model N accepted valid bad same cross maxU
    @test bad == 0 && valid == (model === :cld2x2 ? 367 : 327)
end
for m in (:cld2x2, :cld3x3)
    test_grid(8000, m)
end

include_string(
    Main,
    replace(
        read("benchmark/raycon_absorption_reference.jl", String),
        "module RayconReference" => "module NoLandau",
        "(mirror^2 + landau^2)" => "mirror^2",
    ),
)
include_string(
    Main,
    replace(
        read("benchmark/raycon_absorption_reference.jl", String),
        "module RayconReference" => "module HalfDepth",
        "2sqrt(pi)" => "sqrt(pi)",
    ),
)
@testset "Additional wrong-method controls" begin
    for ref in (NoLandau, HalfDepth)
        a, b = map(n -> ref.integrate(ref.gains(), n), (8192, 16384))
        @test maximum(abs, (b.electron - a.electron, b.ion - a.ion, b.left - a.left)) < 2e-8
        @test abs(b.electron + b.ion + b.left - 1) < 2e-8
        @test abs(b.electron - 0.6661846027189823) > 0.1
        @show ref b.electron b.ion
    end
end
module Case33
include(abspath("validation/33_raycon_paper_validation/run.jl"))
const dest = mktempdir()
@assert _run_single_case_main(
    VALIDATION_CASE,
    ["--artifact-dir", dest];
    default_artifact_dir = dest,
) == 0
end


@assert !haskey(ENV, "PMI_RANK")
ENV["HPIC_TEST_PROCESSES"] = "1"
append!(
    ARGS,
    [
        "raycon/raycon",
        "raycon/annulus_heating",
        "raycon/annulus_feedback",
        "electrons/annulus_rf_heating",
    ],
)
include(abspath("test/runtests.jl"))
