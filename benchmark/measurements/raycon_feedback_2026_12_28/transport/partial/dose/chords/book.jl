using Test, HybridPlasmaPIC
const H = HybridPlasmaPIC
const R = H.Raycon
@assert startswith(pathof(H), pwd())
@show VERSION pathof(H) Threads.nthreads()
@testset "Native cumulative-loss arithmetic after a change in the dominant species" begin
    # As in integrate_amplitude, a nonzero segment launch uses relative
    # log power and deposits. Conversion adds prior deposits, as in _join_amplitude_segments.
    for l0 in (0.0, -0.8270472610886603, -41.0, 690.0), inherited in (0.0, 0.5)
        @testset "launch $l0 prior $inherited" begin
            for x in (-0.5, -1.0, -4.0, -20.0, -31.5, -36.5)
                before = [0.0, 0.0, 0.0]
                first = R._book_deposition!([-expm1(x), 0.0, x], before, 1:2, 0.0)
                for y in (prevfloat(x), x - 1e-9, x - 1.0)
                    remaining = exp(x) * (-expm1(y - x))
                    second = R._book_deposition!([first[1], remaining, y], first, 1:2, 0.0)
                    dose = hcat(before, first, second)
                    relative = dose[1:2, :]
                    relative .*= exp(l0)
                    relative[1, :] .+= inherited
                    w = (; lnP = vec(dose[end, :]) .+ l0, dep = relative)
                    println((;
                        l0,
                        inherited,
                        x,
                        y,
                        remaining,
                        booked = second[2],
                        ratio = second[2] / remaining,
                    ))
                    @test H._tah_ray_dose_limit(w, 1, 3) === nothing
                end
            end
        end
    end
end
