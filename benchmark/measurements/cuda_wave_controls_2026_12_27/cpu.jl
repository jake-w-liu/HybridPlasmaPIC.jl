# CPU controls for the three archived NVIDIA experiments. With --continuum
# also assert the original order requirements on the replicated profiles.
using HybridPlasmaPIC, Test
include("electrostatic.jl")
include("linear.jl")
isempty(ARGS) || ARGS == ["--continuum"] || error("expected no arguments or --continuum")
const CONTINUUM = !isempty(ARGS)

# Read the numerical rows in the archived logs without executing their
# contents. A missing or duplicated row is an error.
function archived(folder, filename, prefix)
    lines = readlines(joinpath(@__DIR__, "..", folder * "_2026_12_27", filename * ".txt"))
    return only(filter(startswith(prefix), lines))
end

function cic_archive(D)
    s = archived("cuda_cartesian_electrostatic", "cewave1", "(D = $D, T = Float64,")
    values = only(match(r", mesh = \[([^\]]+)\]", s).captures)
    return [parse.(Float64, split(row)) for row in split(values, ";")]
end

function advance(ps::ParticleSet{D,Float64}, m, shape) where {D}
    grid = FourierGrid(ntuple(_ -> m, D), ntuple(_ -> 8.0, D))
    state = init_espic!(ElectrostaticPIC(grid, 0; n0 = 1, shape), ps)
    for _ = 1:STEPS
        step_espic!(state, ps, 1 / STEPS)
    end
    # The host solver saves velocities at the last half step. Complete
    # the final half kick to compare with the device Verlet endpoint.
    gather_vector!(state.Ep, state.E, ps, grid, shape)
    velocity = ntuple(d -> ps.v[d] .- state.Ep[d] ./ (2STEPS), 3)
    return (; x = ps.x, v = velocity)
end

# Expand the centred CIC assignment in displacement. The sin(2 theta)
# coefficient of acceleration has contributions from both the shifted
# gather and the quadratic term in the tensor-product deposition.
function quadratic(D, m)
    k = pi / 4
    c(r) = cospi(r / m)
    b(r) = 2sinpi(r / m) / (8 / m)
    frequency2(r) = b(r) * c(r)^(2D - 1) / (r * k)
    factor(r) = b(r)^2 * c(r)^(2D - 2)
    Q = (4D * factor(1) - (D - 1) * factor(2)) / (8k)
    x = y = w = 0.0
    v = 1.0
    h = 1 / STEPS
    # x and v divide out A. The second harmonic y,w divides out A^2.
    for i = 1:STEPS
        x += h * v
        y += h * w
        kick = i == STEPS ? h / 2 : h
        v -= kick * frequency2(1) * x
        w += kick * (Q * x^2 - frequency2(2) * y)
    end
    return (y, w)
end

function harmonic(D, m, A, shape)
    result = plane_solution(D, m, shape; amplitude = A)
    basis = [sinpi(2 * (2j + D) / m) for j = 0:m-1]
    project(v) = 2sum(basis .* v) / (m * A)
    return (project(result.x), project(result.v))
end

function check_es(D, shape)
    original = cic_archive(D)
    errors = map(enumerate(MESHES)) do (j, m)
        reference = plane_solution(D, m, shape)
        result = advance(electrons(Val(D), m, Float64), m, shape)
        e = compare_planes(result, m, reference)
        delta = (e.position - original[1][j], e.velocity - original[2][j])
        println((; D, shape, m, e..., delta, reference.span))
        @test e.discrete < 1e-9
        if shape isa CIC
            @test maximum(abs, delta) < 1e-9
            prediction = quadratic(D, m)
            defects = map((1 / 16, 1 / 32, 1 / 64, 1 / 128)) do A
                maximum(abs, harmonic(D, m, A, shape) .- A .* prediction)
            end
            println((;
                D,
                m,
                predicted = AMPLITUDE .* prediction,
                defects,
                orders = orders(defects),
            ))
            @test all(2.95 .< orders(defects) .< 3.05)
            @test last(defects) < 1e-7
        end
        println((; D, m, shape, second_harmonic = harmonic(D, m, AMPLITUDE, shape)))
        e
    end
    for quantity in (:position, :velocity)
        p = orders(getproperty.(errors, quantity))
        println((; D, shape, quantity, p))
        if shape isa TSC || CONTINUUM
            @test all(1.7 .< p .< 2.2)
        end
    end
end

function sound(m, gamma, steps)
    grid = FourierGrid((m,), (1.0,))
    ions = ParticleSet{1,Float64}(4m)
    ions.weight .= 1 / (4m)
    A = 1 / 128
    x = [(j + 0.5) / (4m) for j = 0:4m-1]
    s = sinpi.(2x)
    ions.x[1] .= x
    ions.v[1] .= A .* s
    model = HybridModel(PolytropicElectrons(inv(gamma), 1.0, gamma))
    st = HybridStepper(grid, model, TSC(), 4m)
    init!(st, ions)
    h = 1 / (4steps)
    for _ = 1:steps
        step!(st, ions, h)
    end
    c = cospi.(2 .* (0:m-1) ./ m)
    density = -2sum(c .* (st.fields.n .- 1)) / (m * A)
    pressure = -2sum(c .* (st.fields.pe .- inv(gamma))) / (m * A)
    velocity = 2sum(s .* ions.v[1]) / (4m * A)
    linear = linear_density(m, steps)
    @test abs(sum(st.fields.n) / m - 1) <= 16eps(Float64)
    @test max(abs(linear - density), abs(linear - pressure)) < 0.0002
    actual = (density, pressure, velocity)
    if steps == m
        line =
            archived("cuda_polytropic_power", "pg1acoustic641", "(T = Float64, g = $gamma, n = $m,")
        values = match(r"density = ([^,]+), pressure = ([^,]+), velocity = ([^,]+)", line)
        delta = maximum(abs, actual .- parse.(Float64, values.captures))
        @test delta < 1e-9
        println((; m, gamma, steps, delta))
    end
    errors = abs.(actual .- (1, 1, cospi(0.5 - h)))
    println((; m, gamma, steps, linear, actual, errors))
    return errors
end

function check_sound(gamma, factor)
    residual = map((64, 128, 256)) do m
        lead = (1 / (128factor^2) - 1 / 768) * (2pi / m)^2
        abs(linear_density(m, factor * m) - 1 - lead)
    end
    @test all(3.9 .< orders(residual) .< 4.1)
    values = [sound(m, gamma, factor * m) for m in (8, 16, 32, 64)]
    for (j, quantity) in enumerate((:density, :pressure, :velocity))
        e = getindex.(values, j)
        p = orders(e)
        println((; gamma, factor, quantity, p))
        @test e[end] < 0.003
        if factor == 8 || CONTINUUM
            @test minimum(p) > 1.7
        end
    end
end

# At a uniform density and K, all nodes with the same sum of indices
# have the same temperature. The density is one and gamma is two.
# Apply the 5-point operator on that plane index directly to the stored
# pressure. Do not round either of the two face contributions to T.
function heat(T, D, m)
    b = (1, -2, 3)[1:D]
    A = 14D + 3sum(abs2, b)
    C = 3 * (sum(b)^2 - sum(abs2, b))
    dx = 4 / m
    wave = cospi.(2 .* (0:m-1) ./ m)
    p = Float64.(T.(1 .+ wave ./ 4))
    second(j) = (circshift(p, j) - p) + (circshift(p, -j) - p)
    rate = (4A .* second(1) + C .* second(2)) ./ (4 * 224dx^2)
    k = pi / 2
    continuum = k^2 * (A + C) / 224
    symbol = (A * (2sinpi(1 / m))^2 + C * sinpi(2 / m)^2) / (224dx^2)
    ideal = abs(symbol - continuum) / 4
    sampled = maximum(abs, rate + (continuum / 4) .* wave)
    quantization = maximum(abs, rate + (symbol / 4) .* wave)
    prefix = "(T = $T, D = $D, m = $m, "
    file = m == 64 ? "face3ref" : "face3phys"
    s = archived("cuda_paired_faces", file, prefix)
    device = parse(Float64, only(match(r"continuum = ([^,)]+)", s).captures))
    delta = abs(device - sampled)
    println((; T, D, m, ideal, sampled, quantization, device, delta))
    @test abs(sum(rate)) <= 8eps(Float64) * m
    @test quantization <= 4D * eps(T) / dx^2
    @test delta <= 4D * eps(T)
    return (; ideal, sampled, device)
end

function check_heat(T, D)
    rows = [heat(T, D, m) for m in (8, 16, 32, 64)]
    for kind in (:ideal, :sampled, :device)
        p = orders(getproperty.(rows, kind))
        println((; T, D, kind, p))
        if CONTINUUM && kind == :sampled
            # The original pointwise screen used 8, 16 and 32 cells.
            @test all(1.8 .< p[1:2] .< 2.2)
        end
    end
end

println((; julia = VERSION, threads = Threads.nthreads(), continuum = CONTINUUM))
@testset "CPU wave comparisons" begin
    @testset "ES D=$D, $shape" for D = 1:3, shape in (CIC(), TSC())
        check_es(D, shape)
    end
    @testset "Acoustic gamma=$gamma, steps per cell=$factor" for gamma in (4 / 3, 5 / 3, 3.0),
        factor in (1, 4, 8)

        check_sound(gamma, factor)
    end
    @testset "Heat $T D=$D" for T in (Float32, Float64), D = 1:3
        check_heat(T, D)
    end
    println((; peak_bytes = Int(Sys.maxrss())))
end
