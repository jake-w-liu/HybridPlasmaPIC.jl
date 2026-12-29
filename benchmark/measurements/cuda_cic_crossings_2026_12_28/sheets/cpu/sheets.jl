include("../trajectory.jl")
using FFTW
FFTW.set_num_threads(1)
println((;
    VERSION,
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
    fftw = FFTW.get_num_threads(),
    package = pathof(HybridPlasmaPIC),
))
function testgrid(::Val{D}, T, m, shape, pair, N) where {D}
    n = ntuple(_ -> m, D)
    g = FourierGrid(n, ntuple(_ -> T(8), D))
    ps = fullrows(Val(D), T, :classical, m, 0.5, pair)
    st = init_espic!(
        ElectrostaticPIC(
            g,
            ps;
            shape,
            particle_coordinates = T === Float32 ? :compensated : nothing,
            background_charge = pair ? 0 : 1,
        ),
        ps,
    )
    for _ = 1:N
        step_espic!(st, ps, T(1 / N))
    end
    d = electrostatic_diagnostics(st, ps)
    @test d.net_charge == 0
    @test d.velocity_time_offset == -1 / (2N)
    @test abs(Float64(d.deposited_charge)) / SIDE^D <= 16eps(T)
    @test all(isfinite, (d.field, d.total))
    # Complete the host leapfrog's missing half-kick for endpoint comparison.
    for r in ps
        gather_vector!(st.Ep, st.E, r, g, shape)
        for axis = 1:3
            r.v[axis] .+= r.q .* st.Ep[axis] ./ (2N)
        end
    end
    ref = particles(D, :classical, m, nameof(typeof(shape)); pair, N)
    gap = measured(ps, nothing, m, 0.5, ref)
    println((; D, T, m, shape, pair, gap...))
    @test maximum(gap.errors) < (T === Float32 ? 6e-5 : 1e-9)
end
@testset "Public CPU electrostatic species model" begin
    for T in (Float64, Float32),
        shape in (CIC(), TSC()),
        (D, m) in ((1, 128), (2, 16), (3, 8)),
        pair in (false, true)

        testgrid(Val(D), T, m, shape, pair, 128)
    end
    println((; maxrss = Int(Sys.maxrss())))
end
