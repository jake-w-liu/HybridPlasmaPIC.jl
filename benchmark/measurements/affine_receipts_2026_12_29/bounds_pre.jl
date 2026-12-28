include("oracle.jl")
function measured_root(a, b, c)
    H._round_inverse_root_sum(BigFloat, a, b, c, "probe")
    return @timed H._round_inverse_root_sum(BigFloat, a, b, c, "probe")
end
function probe()
    lim = (Base.MPFR.get_emin(), Base.MPFR.get_emax())
    println("native exponent limits=", lim)
    rows = []
    target = setprecision(BigFloat, 700) do
        1 + inv(sqrt(BigFloat(2)))
    end
    setprecision(BigFloat, 90) do
        for width in (256, 16384, 262144, 4194304)
            try
                Base.MPFR.set_emin!(-width)
                Base.MPFR.set_emax!(width)
                r = measured_root(Q(1), Q(1), Q(2))
                push!(rows, (; width, bytes = r.bytes, seconds = r.time, value = r.value))
            finally
                Base.MPFR.set_emin!(lim[1])
                Base.MPFR.set_emax!(lim[2])
            end
        end
        for r in rows
            println(r)
        end
        @testset "BigFloat bracket respects actual operand widths" begin
            @test all(row -> row.value == BigFloat(target), rows)
            @test rows[end].bytes < 4 * rows[1].bytes
        end
    end
end
probe()
