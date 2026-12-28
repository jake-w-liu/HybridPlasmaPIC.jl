using HybridPlasmaPIC, Test
import MPI, PencilArrays, PencilFFTs
ensure_mpi_initialized!()
const COMM = MPI.COMM_WORLD
const P = Int(MPI.Comm_size(COMM))
const R = Int(MPI.Comm_rank(COMM))
const H = HybridPlasmaPIC
const E = Base.get_extension(H, :HybridPlasmaPICPencilFFTSExt)
const Q = Rational{BigInt}
function compare(T, side, step_scale, v)
    n = (side, side, side)
    L = T.(n)
    h = T(step_scale) * floatmin(T)
    g = distributed_fourier_grid(n, L; process_grid = (P, 1))
    indices = (R+1):P:side^2
    cells = CartesianIndices((side, side))
    ps = [ParticleSet{3,T}(length(indices); q = q, m = 1) for q in (1, -1)]
    for (p, j) in enumerate(indices)
        ps[2].x[1][p] = T(2)
        for d = 2:3, s in ps
            s.x[d][p] = T(cells[j][d-1] - 1)
        end
        ps[1].v[1][p] = v
    end
    st = distributed_implicit_empic(g, ps; c = 2, mobile = [true, false], memory = 3)
    init!(st, ps)
    try
        step!(st, ps, h)
    catch err
        R == 0 && println((T, side, h, v, sprint(showerror, err)))
        rethrow()
    end
    f = st.fields
    d = implicit_em_diagnostics(st)
    # The charge rate is represented only at x=1. DC drops out,
    # every other mode of dJ/dx must be negative charge rate.
    rate = T(Q(h * v) / Q(h))
    mean = rate / T(side)
    divj = distributed_field(g)
    H.SpectralOperators.divergence!(divj, f.J, g)
    dev = zero(T)
    err = zero(T)
    dj = PencilArrays.global_view(divj)
    j = PencilArrays.global_view(f.J[1])
    # Fourier sum of the 1D current with the exact raw uniform mode.
    function target(i)
        T(
            Float64(v) / side -
            Float64(rate) / pi * sum(m -> sinpi(2 * m * (i - 1) / side) / m, 1:(side÷2)),
        )
    end
    for I in CartesianIndices(dj)
        dev = max(dev, abs(dj[I] - (mean - (I[1] == 2 ? rate : zero(T)))))
        err = max(err, abs(j[I] - target(I[1] - 1)))
    end
    dev = MPI.Allreduce(dev, max, COMM) / abs(rate)
    err = MPI.Allreduce(err, max, COMM) / abs(rate)
    @test dev <= 64eps(T)
    @test err <= 64eps(T)
    R == 0 && println((T, side, h, v, rate, dev, err, d.last_report.continuity))
    flush(stdout)
end
@testset "Independent 1D projected current from a 3D plane $T" for T in (Float32, Float64)
    for v in (T(0.1023), T(0.155), T(0.00001))
        for multiple in (2, 3, 32, 37, 131072)
            compare(T, 9, multiple, v)
        end
    end
    p = T == Float32 ? 60 : 500
    q = T == Float32 ? 80 : 560
    for jitter in (T(1), T(1.25))
        compare(T, 9, ldexp(one(T), -exponent(floatmin(T)) - p), ldexp(jitter, -q))
    end
end
