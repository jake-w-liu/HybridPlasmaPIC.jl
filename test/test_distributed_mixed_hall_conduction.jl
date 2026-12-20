using HybridPlasmaPIC, PencilArrays, PencilFFTs, MPI, Random, Test

# Electron conduction of the distributed mixed Hall advance. The serial edge kernel on
# gathered fields must give the same bits for every rank count, and one public advance of
# resting electrons must follow an independent integration of the heat equation.

const _MHX_ALIGNED = (
    parallel = 1 / 16,
    perpendicular = 1 / 64,
    reference_temperature = 3 / 2,
    magnetic_scale = 1 / 8,
)
const _MHX_LIMITED = merge(_MHX_ALIGNED, (electron_mass = 1 / 4, alpha = 1 / 16))

_mhx_convert(::Type{T}, law::Number) where {T} = T(law)
_mhx_convert(::Type{T}, law) where {T} = map(T, law)

function _mhx_owned(op, values)
    field = distributed_field(op)
    ranges = PencilArrays.range_local(PencilArrays.pencil(field), PencilArrays.LogicalOrder())
    copyto!(parent(field), view(values, ranges...))
    return field, ranges
end

function _mhx_workspace(op, law)
    inflow = one(eltype(op.dx))
    return distributed_mixed_hall_step_workspace(
        op;
        electron_inflow_pressure = (inflow, inflow),
        electron_conductivity = law,
    )
end

# Edge transfers and entropy of global fields through the distributed kernel.
function _mhx_distributed_edges(ext, op, law, p, n, B)
    work = _mhx_workspace(op, law).thermal.conduction
    local_p, ranges = _mhx_owned(op, p)
    local_n, local_B = first(_mhx_owned(op, n)), map(b -> parent(first(_mhx_owned(op, b))), B)
    stage = (pressure = parent(local_p), density = parent(local_n))
    ext._mixed_pencil_prepare_conduction!(work, stage.pressure, stage.density)
    received = ext._mixed_pencil_exchange_heat!(work, op)
    entropy = ext._mixed_pencil_heat_edges!(work, stage, local_B, received)
    work.samples === nothing || @test ext._mixed_pencil_exchange_heat_samples!(work, op)
    return work, entropy, ranges
end

@testset "Distributed mixed Hall heat edges in $T" for T in (Float32, Float64)
    ensure_mpi_initialized!()
    H, comm = HybridPlasmaPIC, MPI.COMM_WORLD
    ext = Base.get_extension(H, :HybridPlasmaPICPencilFFTSExt)
    # Eight ranks need eight x nodes in two dimensions, so that no pencil is empty.
    for (shape, lengths) in (((9, 8), (T(1), T(2))), ((5, 8, 8), (T(1), T(2), T(1))))
        D = length(shape)
        serial = MixedShockOperators(shape, lengths)
        op = distributed_mixed_shock_operators(shape, lengths; comm)
        rng = Xoshiro(17)
        none = ntuple(_ -> nothing, D)
        axes_law = ntuple(d -> T(1 // 2^d), D)
        laws = (T(1 / 8), axes_law, _MHX_ALIGNED, _MHX_LIMITED)
        # The second pressure makes the field-aligned laws use rational arithmetic.
        for law in laws, scale in (T(1), T(1.0e-25))
            settings = _mhx_convert(T, law)
            p = scale .* (1 .+ rand(rng, T, shape))
            n = 1 .+ rand(rng, T, shape)
            B = ntuple(_ -> randn(rng, T, shape), 3)
            reference = H._open_hall_make_conduction(serial, settings)
            expected = H._exact_rational(
                H._open_hall_heat_edges!(reference.transfer, none, reference.law, p, n, B, none),
            )
            work, entropy, ranges = _mhx_distributed_edges(ext, op, settings, p, n, B)
            for d = 1:D
                @test isequal(work.transfer[d], reference.transfer[d][ranges...])
                below = work.below[d]
                below === nothing && continue
                previous = mod1(first(ranges[d]) - 1, shape[d])
                plane = reference.transfer[d][Base.setindex(ranges, previous:previous, d)...]
                @test isequal(below, vec(plane))
            end
            z = zero(Rational{BigInt})
            total, split = ext._pencil_exact_sum(
                () -> (entropy, ext._mixed_pencil_split_heat(work)),
                comm,
                "Heat edge test",
                "owned entropy",
                "global entropy",
                (z, z),
                (a, b) -> map(+, a, b),
            )
            @test total == expected && iszero(split)
            @test expected > 0
        end
    end
end

# d(pe)/dt of resting electrons at unit density. Each node samples its backward and its
# forward neighbors; an x end node reflects the missing one.
function _mhx_heat_rate(p, law, B, shape, spacing)
    D = length(shape)
    H(i) = (i == 1 || i == shape[1] ? 1 / 2 : 1.0) * spacing[1]
    area = prod(spacing[2:D])
    rate = zero(p)
    for I in CartesianIndices(p), side in (-1, 1)
        Θ, i = p[I], Tuple(I)
        σ = ntuple(d -> d == 1 && !(1 <= i[1] + side <= shape[1]) ? -side : side, D)
        J = ntuple(d -> Base.setindex(I, mod1(i[d] + σ[d], shape[d]), d), D)
        mean = ntuple(d -> 2 * Θ * p[J[d]] / (Θ + p[J[d]]), D)
        slope = ntuple(d -> σ[d] * (p[J[d]] - Θ) / (spacing[d] * Θ * p[J[d]]), D)
        v = mean .* slope
        s = min(1, Θ / law.reference_temperature)^(5 / 2)
        along = (law.parallel - law.perpendicular) / (sum(abs2, B) + law.magnetic_scale^2)
        isotropic = law.parallel - along * sum(abs2, B)
        q = s .* (isotropic .* v .+ along .* B[1:D] .* sum(B[1:D] .* v))
        if haskey(law, :alpha)
            cap = law.alpha * Θ * sqrt(Θ / law.electron_mass)
            q = q .* (cap / (cap + sum(abs.(mean .* q))))
        end
        for d = 1:D
            heat = σ[d] * area * H(i[1]) / 2 * mean[d] * q[d] / spacing[d]
            rate[I] += heat / (area * H(i[1]))
            rate[J[d]] -= heat / (area * H(J[d][1]))
        end
    end
    return rate .* (2 / 3)
end

@testset "Distributed mixed Hall conduction of resting electrons" begin
    ensure_mpi_initialized!()
    T, comm, h = Float64, MPI.COMM_WORLD, 1 / 128
    shape, lengths = (5, 8, 8), (1.0, 2.0, 1.0)
    spacing = (1 / 4, 1 / 4, 1 / 8)
    op = distributed_mixed_shock_operators(shape, lengths; comm)
    physics = HybridModel(EvolvingElectrons(5 / 3); nfloor = 1 / 16)
    start = 1 .+ rand(Xoshiro(23), T, shape) ./ 2
    field = (0.0, 0.25, 0.125)
    for law in (_MHX_ALIGNED, _MHX_LIMITED)
        rate(p) = _mhx_heat_rate(p, law, field, shape, spacing)
        k1 = rate(start)
        k2 = rate(start .+ h / 2 .* k1)
        k3 = rate(start .+ h / 2 .* k2)
        k4 = rate(start .+ h .* k3)
        expected = start .+ h / 6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)

        B = ntuple(c -> first(_mhx_owned(op, fill(field[c], shape))), 3)
        velocity = ntuple(_ -> fill!(distributed_field(op), 0.0), 3)
        density = fill!(distributed_field(op), 1.0)
        pressure, ranges = _mhx_owned(op, start)
        out_B, out = ntuple(_ -> distributed_field(op), 3), distributed_field(op)
        work = _mhx_workspace(op, law)
        # The rounding noise of curl(grad(pe)) is the whole magnetic rate.
        report = advance_mixed_hall_field!(
            out_B,
            out,
            B,
            pressure,
            density,
            velocity,
            physics,
            op,
            work,
            h;
            atol = 1.0e-12,
            state_atol = 1.0e-12,
            work_atol = 1.0e-12,
        )
        deviation = maximum(abs, parent(out) .- view(expected, ranges...))
        change = maximum(abs, expected .- start)
        @test MPI.Allreduce(deviation, MPI.MAX, comm) <= 1.0e-12
        @test change > 1.0e-3
        heat = report.thermal.conduction
        @test heat.ideal_entropy > 0
        # Conduction only moves energy, up to the rounding of the stored rates.
        @test abs(heat.energy_defect) <= 1.0e-14
        @test abs(report.thermal.energy_after - report.thermal.energy_before) <= 1.0e-13
    end
end
