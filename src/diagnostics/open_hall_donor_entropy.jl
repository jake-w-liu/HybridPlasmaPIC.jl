# For each accepted heat Q going from Th to Tc, expand
# Q * (1/(Tc + ε) - 1/(Th + ε)) at ε = 0 from above. A cold
# receiver gives a pole of residue Q and a finite term -Q/Th.
mutable struct _OpenHallEntropySum
    gross_heat::_OpenHallQ
    warm_production::_OpenHallQ
    cold_heat::_OpenHallQ
    cold_donor_loss::_OpenHallQ
end

function _OpenHallEntropySum()
    z = zero(_OpenHallQ)
    return _OpenHallEntropySum(z, z, z, z)
end

function _open_hall_entropy_transfer!(record, left, right, transfer, divisor)
    iszero(transfer) && return nothing
    hot, cold = transfer > 0 ? (left, right) : (right, left)
    hot > cold >= 0 ||
        throw(ArgumentError("open Hall donor heat must move from a warmer to a cooler node"))
    amount = abs(transfer) / divisor
    record.gross_heat += amount
    if iszero(cold)
        record.cold_heat += amount
        record.cold_donor_loss += amount / hot
    else
        record.warm_production += amount * (hot - cold) / (cold * hot)
    end
    return nothing
end

function _open_hall_interior_entropy!(entropy, energy, transfers, diffusion, divisor)
    inverse = entropy.inverse_capacity
    for e in eachindex(transfers)
        heat = transfers[e]
        iszero(heat) && continue
        i, j = diffusion === nothing ? (e, e + 1) : (diffusion.faces[e][1], diffusion.faces[e][2])
        _open_hall_entropy_transfer!(
            entropy.interior,
            energy[i] * inverse[i],
            energy[j] * inverse[j],
            heat,
            divisor,
        )
    end
    return nothing
end

function _open_hall_bath_entropy!(entropy, side, i, reservoir, energy, heat, divisor)
    iszero(heat) && return nothing
    capacity = _exact_rational(entropy.bath.faces[side].heat_capacity)
    return _open_hall_entropy_transfer!(
        entropy.faces[side],
        reservoir / capacity,
        energy * entropy.inverse_capacity[i],
        heat,
        divisor,
    )
end

function _open_hall_entropy_summary(records)
    warm = sum(r -> r.warm_production, records)
    cold = sum(r -> r.cold_heat, records)
    return (
        gross_heat = sum(r -> r.gross_heat, records),
        production = iszero(cold) ? warm : :positive_infinity,
        warm_production = warm,
        cold_heat = cold,
        regular_part = warm - sum(r -> r.cold_donor_loss, records),
    )
end

function _open_hall_donor_entropy(st)
    witness = _open_hall_donor_witness(st)
    witness === nothing && return nothing
    interior = _OpenHallEntropySum()
    faces = (_OpenHallEntropySum(), _OpenHallEntropySum())
    conduction = _open_hall_conduction_history(_open_hall_conduction(st))
    bath = _open_hall_electron_bath(st)
    if conduction !== nothing || bath !== nothing
        # The field substep freezes density at the opening ion deposit.
        # The closing density already includes ion motion and any births.
        Q = _exact_rational
        area = prod(Q, Base.tail(st.op.dx))
        specific = (Q(st.model.closure.γ) - 1) / area
        inverse_capacity = map(CartesianIndices(st.op.n)) do I
            specific / (Q(st.op.sbp.H[I[1]]) * Q(witness.opening_density[I]))
        end
        entropy = (; interior, faces, inverse_capacity, bath)
        reservoirs = _open_hall_bath_history(bath)
        history = (
            st.last_dt[],
            st.last_report,
            st.thermal.history[],
            conduction,
            reservoirs,
            entropy,
        )
        if _open_hall_multidim_donor(st) === nothing
            _open_hall_replay_planar_pressure(st, witness, st.fields.pe, history...)
        else
            _open_hall_replay_multidim_pressure(st, witness, st.fields, history...)
        end
        if conduction !== nothing
            heat = conduction.last
            interior.gross_heat == sum(heat.forward) + sum(heat.backward) ||
                throw(ArgumentError("donor entropy replay differs from gross interior heat"))
        end
        if reservoirs !== nothing
            heat = reservoirs.last
            for side = 1:2
                faces[side].gross_heat == heat.inward[side] + heat.outward[side] ||
                    throw(ArgumentError("donor entropy replay differs from gross reservoir heat"))
            end
        end
    end
    return (
        interior = _open_hall_entropy_summary((interior,)),
        faces = map(r -> _open_hall_entropy_summary((r,)), faces),
        total = _open_hall_entropy_summary((interior, faces...)),
    )
end
