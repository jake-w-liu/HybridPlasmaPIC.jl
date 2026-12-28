include("oracle.jl")
function ratio_sweep()
    observed = NamedTuple[]
    for mode in (RoundNearest, RoundUp, RoundDown, RoundToZero, RoundFromZero), mult in (-1, 1)
        ratio = mult * ((big(2)^260 + 1) // (big(2)^260 - 1))
        setprecision(BigFloat, 90) do
            setrounding(BigFloat, mode) do
                away = mode == RoundFromZero || (mult < 0 ? mode == RoundDown : mode == RoundUp)
                expected = mult * (away ? nextfloat(one(BigFloat)) : one(BigFloat))
                lim = (Base.MPFR.get_emin(), Base.MPFR.get_emax())
                try
                    Base.MPFR.set_emin!(-128)
                    Base.MPFR.set_emax!(128)
                    raw = H._from_exact(BigFloat, ratio)
                    scaled = H._from_exact(BigFloat, ratio, Int128(0))
                    root = try
                        H._round_inverse_root_sum(BigFloat, ratio, Q(0), Q(1), "ratio")
                    catch e
                        e isa ArgumentError ? :threw : rethrow()
                    end
                    ledger = try
                        H._empic_radiation_round(ratio)
                    catch e
                        e isa ArgumentError ? :threw : rethrow()
                    end
                    push!(observed, (; mode, mult, expected, raw, scaled, root, ledger))
                finally
                    Base.MPFR.set_emin!(lim[1])
                    Base.MPFR.set_emax!(lim[2])
                end
            end
        end
    end
    for item in observed
        println(item)
    end
    @testset "Unscaled conversion with compact MPFR and analytic rounding target" begin
        for (; expected, raw, scaled, root, ledger) in observed
            @test raw == expected
            @test scaled == expected
            @test root == expected
            @test ledger == Q(expected)
        end
    end
end
ratio_sweep()
