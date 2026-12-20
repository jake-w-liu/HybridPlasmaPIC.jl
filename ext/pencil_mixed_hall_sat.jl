struct DistributedMixedHallSATWorkspace{T,W,R}
    hall::W
    assembled::NTuple{3,R}
    targets::NTuple{2,NTuple{2,T}}
    speeds::NTuple{2,T}
end

"""
    distributed_mixed_hall_sat_workspace(op; targets, sat_speeds)

Collectively allocate a mixed Hall workspace with fixed magnetic SAT at the
two physical x faces. Supply one `(By, Bz)` target and one nonnegative speed
per face, low face first, at grid precision. All ranks supply the same
controls. As in the raw Hall workspace, returned fields borrow private storage.
"""
function HybridPlasmaPIC.distributed_mixed_hall_sat_workspace(
    op::DistributedMixedShockOperators{D,T};
    targets = nothing,
    sat_speeds = nothing,
) where {D,T}
    context = "Distributed mixed Hall SAT workspace"
    checked_targets, speeds = _agree_configuration(op.comm, context) do
        HybridPlasmaPIC._open_hall_sat_parameters(T, targets, sat_speeds)
    end
    return HybridPlasmaPIC._mpi_collective_stage(op.comm, context, "allocation") do
        hall = HybridPlasmaPIC.distributed_mixed_hall_workspace(op)
        assembled = ntuple(_ -> HybridPlasmaPIC.distributed_field(op), 3)
        DistributedMixedHallSATWorkspace(hall, assembled, checked_targets, speeds)
    end
end

# The serial exact sum stores +0 for either sign of zero in a row with no SAT.
# All unmodified rows can use that identity without converting to rationals.
function _mixed_pencil_sat_rows!(
    out,
    B,
    rate,
    op::DistributedMixedShockOperators{D,T},
    targets,
    speeds,
) where {D,T}
    assembled, field, raw = map(parent, out), map(parent, B), map(parent, rate)
    for c = 1:3
        map!(x -> iszero(x) ? zero(T) : x, assembled[c], raw[c])
    end

    exact = HybridPlasmaPIC._exact_rational
    area = prod(exact, Base.tail(op.dx))
    no_work = zero(Rational{BigInt})
    return ntuple(2) do side
        speed = speeds[side]
        iszero(speed) && return (no_work, no_work, no_work)
        ix = side == 1 ? 1 : op.n[1]
        H = op.sbp.H[ix]
        weight = area * exact(H)
        ideal_work, stored_work, assembly_work = no_work, no_work, no_work
        for c = 2:3, I in CartesianIndices(Base.tail(axes(field[c])))
            index = CartesianIndex((ix, Tuple(I)...))
            b, r = field[c][index], raw[c][index]
            ideal, sat = HybridPlasmaPIC._open_hall_sat_row(b, targets[side][c-1], speed, H)
            isfinite(sat) ||
                throw(ArgumentError("distributed mixed Hall SAT rate exceeds grid range"))
            value = HybridPlasmaPIC._open_hall_sat_assemble(r, sat)
            isfinite(value) ||
                throw(ArgumentError("distributed mixed Hall combined SAT rate exceeds grid range"))
            assembled[c][index] = value

            # Only corrected face rows can contribute. Compare the actually
            # stored full row against the exact sum of the two stored rates.
            weighted_b = weight * exact(b)
            stored_sat = exact(sat)
            ideal_work += weighted_b * ideal
            stored_work += weighted_b * stored_sat
            assembly_work += weighted_b * (exact(value) - exact(r) - stored_sat)
        end
        (ideal_work, stored_work, assembly_work)
    end
end

"""
    mixed_hall_rhs!(out, B, n, ui, physics, op, work::DistributedMixedHallSATWorkspace; pressure=nothing)

Form the raw ideal Hall rate and apply the fixed tangential SAT at both x
faces. Publish all three components together after collective range checks and
the exact work ledger. Return the raw Hall report, assembled rate, and signed
SAT and assembly work. Projection and stepping belong to the caller.
"""
function HybridPlasmaPIC.mixed_hall_rhs!(
    out,
    B,
    n,
    ui,
    physics,
    op::DistributedMixedShockOperators{D,T},
    work::DistributedMixedHallSATWorkspace;
    pressure = nothing,
) where {D,T}
    hall = work.hall
    floor =
        _mixed_pencil_hall_preflight(out, B, n, ui, physics, op, hall, pressure, work.assembled)
    report, _ = _mixed_pencil_sat_stage!(B, n, ui, physics, op, work, pressure, floor)
    _mixed_pencil_publish!(out, report.rate, 3)
    return report
end

# An admitted stage, and the constraint rows of B if a `divergence` array is given.
function _mixed_pencil_sat_stage!(
    B,
    n,
    ui,
    physics,
    op,
    work,
    pressure,
    floor,
    divergence = nothing,
)
    fields, state, failure = _mixed_pencil_hall_rate!(
        nothing,
        B,
        n,
        ui,
        physics,
        op,
        work.hall,
        pressure,
        floor,
        divergence,
    )
    totals = _pencil_exact_sum(
        op.comm,
        "Distributed mixed Hall SAT stage",
        "owned Hall and SAT work",
        "global work assembly",
        ntuple(_ -> zero(Rational{BigInt}), 10),
        (a, b) -> map(+, a, b),
    ) do
        failure === nothing || throw(failure)
        lower, upper = _mixed_pencil_sat_rows!(
            work.assembled,
            B,
            fields.rate,
            op,
            work.targets,
            work.speeds,
        )
        owned = _mixed_pencil_owned_budget(B, fields.E, fields.J, fields.rate, op)
        (owned..., lower..., upper...)
    end
    raw = _mixed_pencil_budget_report(totals[1:4]...)
    ideal = (totals[5], totals[8])
    stored = (totals[6], totals[9])
    assembly = (totals[7], totals[10])
    budget = (
        ideal_sat_work = ideal,
        sat_work = stored,
        sat_rounding_work = map(-, stored, ideal),
        assembly_work = assembly,
        magnetic_power = raw.magnetic_power + sum(stored) + sum(assembly),
    )
    report = (hall = merge(fields, (; budget = raw)), rate = work.assembled, budget = budget)
    return report, state
end
