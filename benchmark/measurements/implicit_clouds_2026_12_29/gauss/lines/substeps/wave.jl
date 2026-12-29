using HybridPlasmaPIC, Test, MPI, PencilFFTs, PencilArrays, LinearAlgebra
include(joinpath(pwd(), "test", "support", "pencil_fields.jl"))
const COMM = MPI.COMM_WORLD
@assert startswith(pathof(HybridPlasmaPIC), pwd()) && VERSION >= v"1.13"
@assert Threads.nthreads() == BLAS.get_num_threads() == 1 && MPI.Comm_size(COMM) == 2
function say(args...)
    RANK == 0 && println(args...)
    flush(stdout)
end
# Centered cardinal B-splines from truncated powers.
function spline(d, x)
    total = 0.0
    for k = 0:d+1
        total += (-1)^k * binomial(d + 1, k) * max(0.0, x + (d + 1) / 2 - k)^d
    end
    total / factorial(d)
end
function wave(T, shape, degree, sign, cycles)
    n = (5, 11, 5)
    g = distributed_fourier_grid(n, T.(n); process_grid = (2, 1))
    h = T(1) / cycles
    k = sign * 2pi / 11
    G = sum(j -> cis(k * j) * spline(degree, 1 / 4 - j), -2:2)
    omega = sqrt((2k)^2 + abs2(G))
    amplitude = 1 / 8
    plane(y) = amplitude * cis(k * y)
    cells = CartesianIndices(n)
    ps = [ParticleSet{3,T}(RANK == 0 ? prod(n) : 0; q, m = 1) for q in (-1, 1)]
    for s = 1:2, p in eachindex(ps[s].weight)
        for d = 1:3
            ps[s].x[d][p] = cells[p][d] - 1 + (d == 2 && s == 1 ? 1 / 4 : 0)
        end
        ps[s].weight[p] = 1
        ps[s].id[p] = p
    end
    tol = T === Float64 ? T(1e-11) : T(128eps(T))
    st = distributed_implicit_empic(
        g,
        ps;
        c = 2,
        shape,
        n_sub = cycles,
        mobile = [true, false],
        nonlinear_atol = tol,
        nonlinear_rtol = 0,
        component_forcing = true,
    )
    fill_cells!(cell -> real(plane(cell[2])), st.fields.E[3])
    fill_cells!(cell -> imag(plane(cell[2])), st.fields.E[1])
    init!(st, ps)
    step!(st, ps, one(T))
    phase = 2cycles * atan(omega * h / 2)
    pref = sin(phase) / omega
    half = (pref + sin(phase - 2atan(omega * h / 2)) / omega) / 2
    err = 0.0
    function meanwave(fields)
        a, b = map(PencilArrays.global_view, (fields[3], fields[1]))
        expected = 0im
        for i in CartesianIndices(a)
            expected += complex(a[i], b[i]) / plane(i[2] - 1)
        end
        MPI.Allreduce(expected, +, COMM) / prod(n)
    end
    for (f, factor) in (
        (st.fields.E, cos(phase)),
        (st.fields.B, k * pref),
        (st.fields.J, abs2(G) * half),
        (st.fields.Jraw, abs2(G) * half),
    )
        err = max(
            err,
            largest_error(cell -> real(plane(cell[2])) * factor, f[3]),
            largest_error(cell -> imag(plane(cell[2])) * factor, f[1]),
        )
    end
    for p in eachindex(ps[1].weight)
        y = cells[ps[1].id[p]][2] - 1
        vel = complex(ps[1].v[3][p], ps[1].v[1][p])
        err = max(err, abs(vel + G * plane(y) * pref))
    end
    err = MPI.Allreduce(err, max, COMM)
    e, b = meanwave(st.fields.E), meanwave(st.fields.B)
    phaseerr = hypot(abs(e - cos(omega)), abs(b * omega / k - sin(omega)))
    report = implicit_em_diagnostics(st).last_report
    @test max(report.gauss, report.magnetic_divergence, report.continuity) <= 256eps(T)
    @test err <= 32tol
    @test report.dt == h && st.step[] == 1
    say((; T, degree, sign, cycles, omega, phaseerr, err))
    phaseerr
end
@testset "Subcycled temporal order" begin
    for (degree, shape) in enumerate((CIC(), TSC(), PCS())), sign in (-1, 1)
        errors = [wave(Float64, shape, degree, sign, count) for count in (2, 4, 8)]
        orders = log2.(errors[1:2] ./ errors[2:3])
        say((; degree, sign, orders))
        @test all(1.8 .< orders .< 2.15)
        @test errors[end] < 0.01
    end
end
