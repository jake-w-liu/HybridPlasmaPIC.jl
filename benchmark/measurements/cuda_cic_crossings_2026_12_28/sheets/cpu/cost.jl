using FFTW, LinearAlgebra, Test
include("../trajectory.jl")
FFTW.set_num_threads(1)
@assert VERSION >= v"1.13" && Threads.nthreads() == BLAS.get_num_threads() == 1
@show VERSION pathof(HybridPlasmaPIC)

function build(policy)
    g = FourierGrid((16384,), (8.0f0,))
    rows = fullrows(Val(1), Float32, :classical, 16384, 0.5, true)
    st = ElectrostaticPIC(g, rows; shape = CIC(), particle_coordinates = policy)
    return init_espic!(st, rows), rows
end

function batch(st, rows)
    for _ = 1:20
        step_espic!(st, rows, 1.0f0 / 128)
    end
    return nothing
end

function measure()
    both = (build(nothing), build(:compensated))
    for i = 1:6, run in both
        batch(run...)
    end
    for i = 1:10, k in (isodd(i) ? (1, 2) : (2, 1))
        st, rows = both[k]
        sample = @timed batch(st, rows)
        println(
            join(
                (
                    "batch",
                    k,
                    i,
                    sample.time,
                    sample.bytes,
                    sample.gctime,
                    Base.summarysize(st.collection),
                ),
                ',',
            ),
        )
        @test all(ps -> all(isfinite, ps.x[1]) && all(isfinite, ps.v[1]), rows)
        @test all(isfinite, st.E[1])
    end
end

@testset "Alternating native and compensated drifts" begin
    measure()
end
