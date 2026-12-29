# Off-grid countercharged circular wave. The m=2 wave propagates along z.
# The velocity component is V=vx+i vy. A lattice j+δ sees G E_j, and
# its deposition multiplies V_j by conj(G), where G is a complex number.
# The two moving species have n q²/m = 1 and 1/2. The fixed middle
# species neutralizes them. Every plane translates without compression.
# B = i k E/ω and V_s = i(q_s/m_s) G_s E/ω eliminate the magnetic force.
using HybridPlasmaPIC, Test, LinearAlgebra, FFTW
@assert VERSION ≥ v"1.13"
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
import MPI, PencilArrays, PencilFFTs
ensure_mpi_initialized!()
const COMM = MPI.COMM_WORLD
const RANK = Int(MPI.Comm_rank(COMM))
const RANKS = Int(MPI.Comm_size(COMM))
@assert RANKS in (2, 4, 8)
RANK == 0 && println((;
    VERSION,
    blas = BLAS.get_num_threads(),
    threads = Threads.nthreads(),
    root = pathof(HybridPlasmaPIC),
))
const N = (3, 9, 9)
const DX = (0.5, 0.125, 1.0)
const L = N .* DX
const VOL = prod(DX)
const K = 4π / L[3]
const A = 1 / 8
const OFF = (1 / 4, 1 / 2, 5 / 8)
const NUMBER = (3 / 4, 5 / 4, 1 / 4)
const CHARGE = (-2, 1, 1)
const MASS = (3, 5, 1 / 2)
const ACTIVE = [true, false, true]
const CELLS = CartesianIndices(N)
const TOL = 1e-11
# Weights on j-1:j+2 for each known offset, calculated as rationals.
tables(::TSC) = (((1, 22, 9, 0), 32), ((0, 49, 78, 1), 128))
tables(::PCS) = (((27, 235, 121, 1), 384), ((27, 1223, 1697, 125), 3072))
tables(::CIC) = (((0, 3, 1, 0), 4), ((0, 3, 5, 0), 8))
function reference(shape)
    g1, g3 = map(tables(shape)) do (coeff, den)
        @assert sum(coeff) == den
        sum(c * cis((j - 2) * K * DX[3]) for (j, c) in pairs(coeff)) / den
    end
    response = abs2(g1) + abs2(g3) / 2
    ω = sqrt(K^2 + response)
    return (; ω, response, v = (im * (-2 / 3) * g1 / ω, 0im, im * 2 * g3 / ω))
end
source(j) = A * cis((j - 1) * K * DX[3])
origin(c, s) = ((c[1] - 1) * DX[1], (c[2] - 1 + 7 / 8) * DX[2], (c[3] - 1 + OFF[s]) * DX[3])
function load_rows(r, ids)
    rows = [ParticleSet{3,Float64}(length(ids); q = CHARGE[s], m = MASS[s]) for s = 1:3]
    for (s, p) in pairs(rows), (i, id) in enumerate(ids)
        c = CELLS[id]
        p.id[i] = id
        p.tag[i] = 20 + s
        p.weight[i] = NUMBER[s] * VOL
        p.x[1][i], p.x[2][i], p.x[3][i] = origin(c, s)
        p.v[1][i], p.v[2][i] = reim(r.v[s] * source(c[3]))
    end
    return rows
end
visible(f) = PencilArrays.global_view(f)
global_max(x) = MPI.Allreduce(x, max, COMM)
global_total(x) = MPI.Allreduce(x, +, COMM)
const GRID = distributed_fourier_grid(N, L; process_grid = (2, RANKS ÷ 2))
function prepare(shape, r)
    rows = load_rows(r, (RANK+1):RANKS:length(CELLS))
    st = distributed_implicit_empic(
        GRID,
        rows;
        shape,
        c = 1,
        mobile = ACTIVE,
        reduce_turns = true,
        component_forcing = true,
        nonlinear_atol = TOL,
        nonlinear_rtol = 0,
        memory = 8,
    )
    return seed!(st, r)
end
function seed!(st, r)
    E, B = map(visible, st.fields.E), map(visible, st.fields.B)
    for c in CartesianIndices(E[1])
        e = source(c[3])
        E[1][c], E[2][c] = reim(e)
        B[1][c], B[2][c] = reim(im * (K / r.ω) * e)
    end
    init!(st, st.owners)
    return st
end
function errors(st, r, phase, opening)
    e = b = v = j = q = x = zero(Float64)
    read2(a, i) = complex(a[1][i], a[2][i])
    f = st.fields
    E, B, J, Jraw = map(z -> map(visible, z), (f.E, f.B, f.J, f.Jraw))
    a, z = visible(f.rho_n), visible(f.rho_np1)
    rot = cis(-phase)
    for c in CartesianIndices(E[1])
        field = rot * source(c[3])
        current = im * (r.response / r.ω) * (rot + cis(-opening)) / 2 * source(c[3])
        e = max(e, abs(read2(E, c) - field) / A, abs(E[3][c]) / A)
        b = max(b, abs(read2(B, c) - im * (K / r.ω) * field) / (A * K / r.ω), abs(B[3][c]) / A)
        j = max(
            j,
            abs(read2(J, c) - current) / A,
            abs(read2(Jraw, c) - current) / A,
            abs(J[3][c]) / A,
            abs(Jraw[3][c]) / A,
        )
        q = max(q, abs(a[c]), abs(z[c]))
    end
    for (s, p) in pairs(st.owners)
        @test global_total(length(p.id)) == length(CELLS)
        @test all(==(UInt32(20 + s)), p.tag)
        for (i, id) in pairs(p.id)
            c = CELLS[Int(id)]
            V = r.v[s] * source(c[3])
            v = max(v, abs(read2(p.v, i) - V * rot) / (ACTIVE[s] ? abs(V) : A), abs(p.v[3][i]) / A)
            d = V * (1 - rot) / (im * r.ω)
            target = origin(c, s) .+ (real(d), imag(d), 0.0)
            for a = 1:3
                δ = p.x[a][i] - target[a]
                x = max(x, abs(δ - round(δ / L[a]) * L[a]) / A)
            end
        end
    end
    return map(global_max, (e, b, v, j, q, x))
end
function runmode(shape, h)
    r = reference(shape)
    st = prepare(shape, r)
    d0 = implicit_em_diagnostics(st)
    steps = Int(1 / h)
    cost = @timed for n = 1:steps
        step!(st, st.owners, h)
        report = st.last_report
        @test maximum((report.gauss, report.continuity, report.magnetic_divergence)) <= 256eps()
        @test maximum((
            report.electric_residual,
            report.magnetic_residual,
            report.velocity_residual,
        )) <= TOL
        @test sum(report.defects) == report.energy_change
    end
    d = implicit_em_diagnostics(st)
    drift = abs(d.total / d0.total - 1)
    θ = 2atan(r.ω * h / 2)
    exact = errors(st, r, steps * θ, (steps - 1) * θ)
    continuous = errors(st, r, r.ω, (1 - h) * r.ω)[1:3]
    @test maximum(exact) < 1e-7
    @test drift < 1e-8
    @test d.particle_charge == 0 && d.current_time_offset == -h / 2
    @test abs(d0.total / (prod(L) * A^2) - 1) < 1e-12
    @test maximum(abs.(continuous .- abs(cis(-steps * θ) - cis(-r.ω)))) < 1e-7
    @test minimum(
        abs(cis(steps * θ) - cis(2steps * atan(reference(alt).ω * h / 2))) for
        alt in (CIC(), TSC(), PCS()) if alt != shape
    ) > 0.005
    ms = global_max(cost.time) * 1e3 / steps
    bytes = global_max(cost.bytes) / steps
    RANK == 0 && println((; RANKS, shape, h, ω = r.ω, exact, continuous, drift, ms, bytes))
    flush(stdout)
    return continuous
end
@testset "Independent offset plasma dispersion" begin
    for shape in (TSC(), PCS(), CIC())
        warm = prepare(shape, reference(shape))
        step!(warm, warm.owners, 1 / 8)
        implicit_em_diagnostics(warm)
        errs = map(h -> runmode(shape, h), (1 / 4, 1 / 8, 1 / 16))
        orders = [log2(errs[i][j] / errs[i+1][j]) for i = 1:2, j = 1:3]
        RANK == 0 && println((; RANKS, shape, orders))
        @test all(x -> 1.9 < x < 2.05, orders)
    end
end
