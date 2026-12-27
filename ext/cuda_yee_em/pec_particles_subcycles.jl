# The two endpoint workspaces alternate on device. Choosing parity from
# the end puts the final motion and fields in the usual publication
# buffers, even during replay of a failed or resized checkpoint.
function _cyp_sum_impulse!(status, total, fine, count)
    i = _ch_index()
    if i <= count
        @inbounds for d = 1:3
            if d != 1 || i < count
                y = CUDA.add_rn(total[d][i], fine[d][i])
                _ch_supported(y) || _ch_flag!(status, 5, i, d)
                total[d][i] = y
            end
        end
    end
    return nothing
end

function _cyp_combine(a, b)
    work = a.current_work + b.current_work
    walls = a.wall_impulse .+ b.wall_impulse
    contacts = Base.checked_add.(a.contacts, b.contacts)
    field = (b.field_energy - a.opening_field_energy) + work
    kinetic = (b.kinetic - a.opening_kinetic) - work
    all(isfinite, (work, walls..., field, kinetic)) ||
        throw(ArgumentError("$_CYP_CONTEXT accumulated fine work or wall impulse is nonfinite"))
    combined = (;
        b...,
        opening_kinetic = a.opening_kinetic,
        opening_field_energy = a.opening_field_energy,
        current_work = work,
        field_work_defect = field,
        particle_work_defect = kinetic,
        wall_impulse = walls,
        contacts,
        continuity_residual = max(a.continuity_residual, b.continuity_residual),
        gauss_residual = max(a.gauss_residual, b.gauss_residual),
    )
    hasproperty(a, :nonlinear) || return combined
    x, y = a.nonlinear, b.nonlinear
    nonlinear = (;
        iterations = Base.checked_add(x.iterations, y.iterations),
        velocity_residual = max(x.velocity_residual, y.velocity_residual),
        ampere_residual = max(x.ampere_residual, y.ampere_residual),
        scaled_residual = max(x.scaled_residual, y.scaled_residual),
    )
    return (; combined..., nonlinear)
end

function _cyp_propose!(st, species, old, next, impulse, motions, step, cfg)
    cycle = st.cycles
    cycle === nothing &&
        return first(_cyp_fine!(st, species, nothing, old, next, impulse, motions, step, cfg))
    s = st.configuration.subcycles
    preceding, input = old, nothing
    # This depth enters the accumulated Ampere error bound. Do not let
    # it overflow when a late history uses a large number of fine steps.
    start = BigInt(step - 1) * s
    total = nothing
    absQ = 0.0
    for k = 1:s
        final_slot = iseven(s - k)
        fields = final_slot ? next : cycle.fields
        motion = final_slot ? motions : cycle.motion
        current = k == 1 ? impulse : cycle.impulse
        receipt, absQ =
            _cyp_fine!(st, species, input, preceding, fields, current, motion, start + k, cfg)
        if k == 1
            total = receipt
        else
            _ch_launch!(
                st,
                "PEC PIC accumulated current",
                _cyp_sum_impulse!,
                st.layout.n + 1,
                impulse,
                current,
            )
            total = _cyp_combine(total, receipt)
        end
        preceding, input = fields, motion
    end
    gauss, continuity = _cyp_constraints(st, old, next, impulse, absQ, start + s)
    return (;
        total...,
        gauss_residual = max(total.gauss_residual, gauss),
        continuity_residual = max(total.continuity_residual, continuity),
    )
end
