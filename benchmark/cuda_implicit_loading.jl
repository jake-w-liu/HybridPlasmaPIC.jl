# Separate quadrature bias and loading noise at fixed mesh and timestep.
# Run with the environments of tools/cuda_tests.jl outside MPI.
using HybridPlasmaPIC, Random, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("requires physical NVIDIA hardware")
CUDA.allowscalar(false)

const CELLS = 8
const DT = 0.25
const C0 = 2.0
const A0 = 1 / 8
const WAVE = 2sinpi(1 / CELLS)
const NODE = (2 + cospi(2 / CELLS)) / 3
const HALF = (23cospi(1 / CELLS) + cospi(3 / CELLS)) / 24
const LIMIT = (NODE^2 + HALF^2) / 2
const SIGMA = abs(HALF^2 - NODE^2) / 2

device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)

# A layer has a single translation (0 or dx/2) across all cells.
# Both translations give the magnetic gather the same spatial phase
# as the electric gather. Each ion velocity stays parallel to B.
function response(half::AbstractVector{Bool}, sign)
    ppc = length(half)
    x = [j + half[r] / 2 for j = 0:(CELLS-1) for r = 1:ppc]
    ps = ParticleSet{1,Float64}(length(x); q = -1, m = 1)
    ps.x[1] .= x
    fill!(ps.weight, 1 / ppc)
    ions = ParticleSet{1,Float64}(
        map(device, ps.x),
        map(device, ps.v),
        device(ps.weight),
        device(ps.id),
        device(ps.tag),
        ps.q,
        ps.m,
    )
    nodes = cispi.((2 / CELLS) .* (0:(CELLS-1)))
    faces = cispi.((2 / CELLS) .* ((0:(CELLS-1)) .+ 0.5))
    pair(z) = (real.(z), sign .* imag.(z))
    E = (zeros(CELLS), pair(A0 .* nodes)...)
    st = cuda_implicit_yee_em_stepper(
        (CELLS,),
        (Float64(CELLS),),
        ions;
        E = map(device, E),
        dt = DT,
        c = C0,
        background_charge = 1,
        atol = 1e-14,
        rtol = 1e-13,
    )
    init!(st)
    step!(st)
    state = cuda_implicit_yee_em_host_snapshot(st)
    q = count(half) / ppc
    s2 = (1 - q) * NODE^2 + q * HALF^2
    z = (DT / 2)^2 * ((C0 * WAVE)^2 + s2)
    a = A0 * DT / (1 + z)
    wantE = pair((A0 * (1 - z) / (1 + z)) .* nodes)
    wantB = pair((sign * WAVE * a) .* faces)
    wantJ = pair((s2 * a * DT / 2) .* nodes)
    shape = repeat(ifelse.(half, HALF, NODE), CELLS)
    wantv = pair(-a .* shape .* cispi.((2 / CELLS) .* x))
    ions1 = only(state.species)
    transverse(u, v) = maximum(d -> maximum(abs, u[d+1] - v[d]), 1:2)
    for (u, v) in
        ((state.fields.E, wantE), (state.fields.B, wantB), (state.impulse, wantJ), (ions1.v, wantv))
        @test transverse(u, v) < 1e-10
        @test maximum(abs, u[1]) < 1e-10
    end
    @test maximum(abs, state.fields.rho) < 1e-10
    @test maximum(abs, rem.(ions1.x[1] - x, CELLS, RoundNearest)) < 1e-10
    report = cuda_implicit_yee_em_host_diagnostics(st).latest
    @test max(report.gauss, report.continuity, abs(report.work.energy_defect)) < 1e-11
    Ey = state.fields.E[2][1]
    measured = (4 / DT^2) * (A0 - Ey) / (A0 + Ey) - (C0 * WAVE)^2
    @test abs(measured - s2) < 1e-10
    return measured
end

function experiment(sign)
    @test SIGMA > 1e-4
    @test abs(response([true, false], sign) - LIMIT) < 1e-10
    bias = map((3, 9, 27, 81)) do ppc
        obs = response(isodd.(1:ppc), sign)
        err = abs(obs - LIMIT)
        @test abs(err - SIGMA / ppc) < 1e-10
        println((; sign, ppc, err, predicted = SIGMA / ppc))
        return err
    end
    orders = log.(bias[1:3] ./ bias[2:4]) ./ log(3)
    @test all(x -> 0.999 < x < 1.001, orders)
    seeds = 1:64
    rms = map((4, 16, 64, 256)) do ppc
        samples = map(seeds) do seed
            half = rand(Xoshiro(0x0701 + seed), Bool, ppc)
            observed = response(half, sign)
            println((; sign, ppc, seed, layers = count(half), observed))
            return observed - LIMIT
        end
        r = sqrt(sum(abs2, samples) / length(seeds))
        sigma = SIGMA / sqrt(ppc)
        # Chebyshev bound for mean square from the binomial fourth moment.
        se2 = sigma^2 * sqrt((2 - 2 / ppc) / length(seeds))
        @test abs(r^2 - sigma^2) <= 4se2
        @test abs(sum(samples) / length(seeds)) < 4sigma / sqrt(length(seeds))
        println((; sign, ppc, r, sigma, se2))
        return r
    end
    slope = log(rms[1] / rms[4]) / log(64)
    @test 0.4 < slope < 0.6
    println((; sign, orders, slope))
end

println((;
    julia = VERSION,
    cuda = Base.pkgversion(CUDA),
    gpu = CUDA.name(CUDA.device()),
    NODE,
    HALF,
    LIMIT,
    SIGMA,
))
@testset "Implicit Yee loading" for sign in (-1, 1)
    stats = @timed experiment(sign)
    println((; sign, stats.time, stats.bytes, stats.compile_time, peak = Sys.maxrss()))
end
