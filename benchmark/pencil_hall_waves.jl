# mpiexec -n 4 julia --threads=1 --project=ENV benchmark/pencil_hall_waves.jl
# Match native pencil evolution at prescribed ion moments to the independent
# dense SBP and Fourier model also used for open_hall_waves.jl.
using LinearAlgebra, HybridPlasmaPIC
import PencilFFTs
include("pencil_ranks.jl")
include("open_hall_waves.jl")

# One transverse wavelength on an interval of length 2π. Unit density
# and By give unit Alfvén speed. The left face supplies the upstream field.
const KY, V, LENGTH_X, DURATION = 1.0, 0.75, 4.0, 0.5
const SPEEDS = (V, 0.0)
const OPTIONS = (atol = 1e-13, work_atol = 1e-13)
const TARGETS = ((1.0, 0.0), (1.0, 0.0))

function reference(nodes, dx)
    # All controls use precisely the same divergence-free, boundary-compatible
    # initial wave. No computed field or projection enters this reference.
    function law(speeds, hall)
        return linear_problem(nodes, dx, KY, V, speeds, 0.0, (false, false); hall)
    end
    matrix, inside, outside = law(SPEEDS, 1)
    coefficients = inside * randn(Xoshiro(2), ComplexF64, 3nodes)
    start = outside * coefficients
    # The SVD only satisfies the homogeneous boundary rows to roundoff.
    # Supply exact zero Bx and Bz on both faces to all four evolutions.
    for i in (1, nodes)
        start[i] = start[2nodes+i] = 0
    end
    finish = outside * (exp(DURATION * matrix) * (inside * start))
    # Keep all components, including any residual perpendicular to the basis.
    weights = fill(dx, nodes)
    weights[[1, end]] ./= 2
    energy(b) = sum(repeat(weights, 3) .* abs2.(b))
    distance(b) = sqrt(energy(b - finish) / energy(finish))
    wrong = map(((SPEEDS, 0), (SPEEDS, -1), ((0.0, 0.0), 1))) do (speeds, hall)
        A, reduce_wave, expand = law(speeds, hall)
        distance(expand * (exp(DURATION * A) * (reduce_wave * start)))
    end
    minimum(wrong) > LIMIT || error("undetected omitted Hall, reversed Hall or missing penalty")
    return (; start, finish, energy, distance, wrong)
end

phase(j) = cispi(2(j - 1) / TRANSVERSE)

function initial!(B, start, nodes)
    for c = 1:3
        tile = PencilArrays.global_view(B[c])
        for I in CartesianIndices(tile)
            i, j = Tuple(I)
            b = start[(c-1)*nodes+i]
            tile[I] = (c == 2) + AMPLITUDE * real(b * phase(j))
        end
    end
    return B
end

function mode(B, nodes, comm)
    wave = zeros(ComplexF64, 3nodes)
    for c = 1:3
        tile = PencilArrays.global_view(B[c])
        for I in CartesianIndices(tile)
            i, j = Tuple(I)
            wave[(c-1)*nodes+i] += (tile[I] - (c == 2)) * conj(phase(j))
        end
    end
    MPI.Allreduce!(wave, +, comm)
    return wave .* (2 / (TRANSVERSE * AMPLITUDE))
end

function run_wave(comm, nodes)
    dx = LENGTH_X / (nodes - 1)
    exact = reference(nodes, dx)
    op = distributed_mixed_shock_operators((nodes, TRANSVERSE), (LENGTH_X, 2pi / KY); comm)
    work = distributed_mixed_hall_step_workspace(op; targets = TARGETS, sat_speeds = SPEEDS)
    physics = HybridModel(IsothermalElectrons(0.1))
    vector() = ntuple(_ -> distributed_field(op), 3)
    density = fill!(distributed_field(op), 1.0)
    ui, B, next = vector(), vector(), vector()
    fill!(ui[1], V)
    predicted = exact.energy(exact.finish) / exact.energy(exact.start)
    show_row(comm; nodes, predicted, exact.wrong)
    errors = Float64[]
    # RK4 on the same spatial operator. Halve dt twice on each mesh to
    # separate temporal error from any change in the spatial discretization.
    for divisor in (8, 16, 32)
        dt = dx / divisor
        steps = Int(DURATION / dt)
        initial!(B, exact.start, nodes)
        for _ = 1:steps
            advance_mixed_hall_field!(next, B, density, ui, physics, op, work, dt; OPTIONS...)
            B, next = next, B
        end
        wave = mode(B, nodes, comm)
        difference = exact.distance(wave)
        measured = exact.energy(wave) / exact.energy(exact.start)
        show_row(comm; nodes, dt, steps, difference, measured)
        push!(errors, difference)
    end
    orders = log2.(errors[1:2] ./ errors[2:3])
    show_row(comm; nodes, orders)
    maximum(errors) <= LIMIT || error("wave differs from the independent dense solution")
    all(p -> 3.6 < p < 4.4, orders) || error("fourth-order field advance did not converge")
end

MPI.Init()
comm = MPI.COMM_WORLD
MPI.Comm_size(comm) in (2, 4, 8) || error("launch on 2, 4 or 8 ranks")
for nodes in (17, 33)
    run_wave(comm, nodes)
end
