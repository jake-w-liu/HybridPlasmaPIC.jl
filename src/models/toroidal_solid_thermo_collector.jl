_tse_thermal_contacts(::Nothing) = nothing
_tse_thermal_contacts(report::_TSEThermalStepReport) = report.contacts
_tse_thermal_contacts(report::_TSEThermoCollectorStepReport) = report.thermal_contacts

_tse_thermal_count(transfers) = sum(row -> BigInt(row.contacts), transfers)
_tse_thermal_rounding(transfers::Vector{_TSETangentialFacet}) =
    _tse_wall_heat(transfers) - sum(row -> row.represented_heat, transfers)

function _tse_check_thermo_collector_facets(st, transfers)
    transfers isa Vector{_TSETangentialFacet} && length(transfers) == length(st._walls) ||
        throw(ArgumentError("solid toroidal mixed-wall thermal receipts must match its facets"))
    for (face, row) in enumerate(transfers)
        _tse_check_thermal_row(st._walls[face], row)
        (!st._absorbing_facets[face] || iszero(row.contacts)) ||
            throw(ArgumentError("solid toroidal collector facet carries thermal re-emission"))
    end
    return nothing
end

function _tse_check_thermo_collector_heat(st, report, rounding, contacts, transfers)
    _tse_check_thermo_collector_facets(st, transfers)
    transfers isa Vector{_TSETangentialFacet} ||
        throw(ArgumentError("mixed collector lacks its thermal transfers"))
    thermal_count = _tse_thermal_count(transfers)
    thermal_count <= contacts ||
        throw(ArgumentError("solid toroidal thermal count exceeds total contacts"))
    collection_rounding = rounding - _tse_thermal_rounding(transfers)
    (thermal_count < contacts || iszero(collection_rounding)) || throw(
        ArgumentError("solid toroidal mixed wall reports collector rounding without collection"),
    )
    report === nothing && return nothing

    report isa _TSEThermoCollectorStepReport ||
        throw(ArgumentError("solid toroidal mixed collector report differs from wall policy"))
    latest = report
    _tse_check_thermo_collector_facets(st, latest.restitution)
    last_rounding, last_contacts = _tse_wall_totals(latest)
    thermal_latest = length(latest.thermal_contacts)
    captured_latest = length(latest.absorbed)
    _tse_thermal_count(latest.restitution) == thermal_latest &&
        BigInt(thermal_latest) + captured_latest == last_contacts &&
        _sce_q_finite(latest.collection_rounding) &&
        (captured_latest > 0 || iszero(latest.collection_rounding)) &&
        last_rounding == _tse_thermal_rounding(latest.restitution) + latest.collection_rounding ||
        throw(ArgumentError("solid toroidal latest thermal and collector exchanges do not close"))
    (
        contacts - thermal_count > captured_latest ||
        collection_rounding == latest.collection_rounding
    ) || throw(
        ArgumentError(
            "solid toroidal accumulated collector rounding differs from its sole collected step",
        ),
    )

    for (current, total, wall) in zip(latest.restitution, transfers, st._walls)
        current.contacts <= total.contacts ||
            throw(ArgumentError("solid toroidal latest diffuse facet count exceeds its history"))
        _tse_check_thermal_row(wall, _tse_restitution_add(total, current, -1))
    end
    return nothing
end

function _tse_mixed_thermal_lineage!(
    counts,
    torque,
    st,
    report,
    seed,
    population,
    slot,
    ell,
    sample,
)
    ordinal, elapsed = 0, zero(_CompositeQ)
    marker = (population, slot)
    events = report.thermal_contacts
    while sample <= length(events)
        event = events[sample]
        hit = event.address
        addressed = (hit.population, hit.slot)
        isless(addressed, marker) && throw(
            ArgumentError(
                "solid toroidal diffuse contact has no opening marker or is out of order",
            ),
        )
        addressed == marker || break
        event.id == seed.id[slot] &&
            event.tag == seed.tag[slot] &&
            1 <= hit.facet <= length(st._walls) &&
            !st._absorbing_facets[hit.facet] &&
            hit.ordinal == ordinal + 1 &&
            hit.ordinal <= st.max_wall_contacts &&
            all(
                _sce_q_finite,
                (
                    hit.elapsed,
                    hit.time_width,
                    event.meridian...,
                    event.incoming_ell,
                    event.outgoing_ell,
                ),
            ) &&
            0 <= hit.time_width <= report.specular.max_time_width &&
            0 <= hit.elapsed <= hit.elapsed + hit.time_width <= report.duration &&
            (iszero(ordinal) || elapsed < hit.elapsed) &&
            all(isfinite, hit.sample) &&
            hit.sample[1] > 0 &&
            event.incoming_ell == ell || throw(
            ArgumentError(
                "solid toroidal diffuse contact has an invalid address, sample or incident phase",
            ),
        )
        _tse_certify_anchor(st.mesh, st._walls, hit.facet, event.meridian)
        R = _exact_rational(st.mesh.R0) + event.meridian[1]
        next_ell = R * _exact_rational(hit.sample[3])
        event.outgoing_ell == next_ell || throw(
            ArgumentError(
                "solid toroidal diffuse release angular momentum differs from its sampled velocity",
            ),
        )
        _, mass = _tse_absorbed_source(st, population, slot)
        torque[hit.facet] += mass * (ell - next_ell)
        counts[hit.facet] += 1
        ordinal, elapsed, ell = hit.ordinal, hit.elapsed, next_ell
        sample += 1
    end
    return ell, sample, ordinal, elapsed
end
