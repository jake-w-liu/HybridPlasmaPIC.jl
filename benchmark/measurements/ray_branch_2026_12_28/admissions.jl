# Characterize every new admission on the original and extended grids.
# No assumption here that a bracket failure means propagation is impossible.
using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, LinearAlgebra, Test
const R = HybridPlasmaPIC.Raycon

function reference(c)
    S, D, P = BigFloat.((c.st.S, c.st.D, c.st.P))
    x, y, z = BigFloat.((c.Nn, c.Nb, c.Np))
    matrix = [
        y^2+z^2-S (-x*y-im*D) (-x*z)
        (-x*y+im*D) x^2+z^2-S (-y*z)
        (-x*z) (-y*z) x^2+y^2-P
    ]
    axes1 = axes(c.DD, 1)
    A = matrix[axes1, axes1]
    return Float64(norm(A * c.pol)), Float64(abs(det(A)) / (x^2 + y^2 + z^2)^2)
end

function examine(model, extended, io)
    grid =
        extended ?
        Iterators.product(
            (0.4, 0.3, 0.5, 0.6, 0.9),
            (3.0, 2.0, 0.5, 0.001),
            (-100.0, -31.5, -200.0, -1000.0),
            (0, -2, 2),
            (-20.0, -30.0, -10.0, -5.0),
        ) :
        Iterators.product(
            (0.4, 0.15, 0.1, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99),
            (0.001, 0.1, 0.5, 1.0, 2.0, 3.0, -0.7, -1.5),
            (-31.5, -50.0, -20.0, -40.0, -1.0, -100.0, -10.0, -25.0, -5.0),
            (0,),
            (-10.0,),
        )
    stats = Dict{Symbol,Int}()
    for (s, theta, kr, m, kphi) in grid
        p = cmod_parameters(; model, kphi)
        function attempt()
            try
                launch_ray(p; s, theta, kr, kz = 0.0, m)
            catch err
                err isa Union{DomainError,ArgumentError} || rethrow()
                return err
            end
        end
        old = Base.ScopedValues.with(attempt, R._legacy_branch_replay => true)
        new = attempt()
        radial(v) = v[3] * cos(theta) - v[4] * sin(theta)
        cls = if old isa Exception
            if new isa Exception
                :refused
            else
                @test occursin("could not bracket", sprint(showerror, old))
                @test -hypot(kr, 0.0) - 1e-10 <= radial(new) <= 0
                :bracket
            end
        elseif abs(radial(old)) > 1e6
            res, det = reference(R._disp_core(p, old...))
            @test det > 1e-3
            new isa Exception ? :false_zero_refused : :false_zero_recovered
        elseif radial(old) > 0
            new isa Exception ? :outward_refused : :outward_recovered
        elseif old == new
            :identical
        else
            @test model === :cld3x3 && extended && s == 0.4 && theta == 2.0 && kphi == -5 && m == -2
            @test abs(radial(old) + 4390.183861936098) < 1e-5
            @test abs(radial(new) + 4390.183861936098) < 1e-8
            @test last(reference(R._disp_core(p, new...))) <
                  last(reference(R._disp_core(p, old...)))
            :polished
        end
        stats[cls] = get(stats, cls, 0) + 1
        output = if new isa Exception
            ("", "", "", "", "")
        else
            core = R._disp_core(p, new...)
            pol, det = reference(core)
            @test radial(new) <= 0
            @test abs(core.U) < 1e-6
            @test norm(core.DD * core.pol) < 1e-6
            @test pol < 1e-6
            # x = R-R₀, z = -ρ sinθ, so kθ ρ = z kR - x kZ.
            m1 = new[2] * new[3] - (new[1] - p.eq.r0) * new[4]
            @test abs(m1 - m) <= 1e-9
            (radial(new), core.U, pol, det, m1)
        end
        println(io, join((model, extended, s, theta, kr, m, kphi, cls, output...), '\t'))
    end
    println((; model, extended, stats))
end

@show VERSION pathof(HybridPlasmaPIC) BLAS.get_num_threads() Threads.nthreads()
open(only(ARGS), "w") do io
    println(
        io,
        "model\textended\ts\ttheta\tkr\tm\tkphi\tdecision\tradial\tU\tpolarization\tdeterminant\tmode",
    )
    @testset "Every launch checked against the full complex matrix" begin
        for extended in (false, true), model in (:cld2x2, :cld3x3)
            @time examine(model, extended, io)
            flush(stdout)
        end
    end
end
