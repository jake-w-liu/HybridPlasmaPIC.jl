function _cst_energy(cfg, populations, positions, velocities)
    Q = _CH._exact_rational
    energy = angular = charge = zero(_CH._CompositeQ)
    for (p, r, v) in zip(populations, positions, velocities)
        for i in eachindex(p.weight)
            weighted_mass = Q(p.m) * Q(p.weight[i])
            tangential = Q(p.ell[i]) / (Q(cfg.R0) + Q(r.x[1][i]))
            energy += weighted_mass * (Q(v[1][i])^2 + Q(v[2][i])^2 + tangential^2) / 2
            angular += weighted_mass * Q(p.ell[i])
            charge += Q(p.q) * Q(p.weight[i])
        end
    end
    return (; energy, angular, charge)
end

function _cst_field_diagnostics(cfg, phase, elements)
    Q = _CH._exact_rational
    potential = map(Q, phase.potential)
    charge = map(Q, phase.charge)
    action = zeros(_CH._CompositeQ, length(cfg.points))
    energy = zero(_CH._CompositeQ)
    for e in elements
        gradient = ntuple(d -> sum(j -> potential[e.nodes[j]] * e.gradient[j][d], 1:3), 2)
        coefficient = Q(cfg.permittivity) * e.volume
        energy += coefficient * _CH._tsm_dot(gradient, gradient) / 2
        for (j, node) in enumerate(e.nodes)
            action[node] += coefficient * _CH._tsm_dot(e.gradient[j], gradient)
        end
    end
    residual = action .- charge
    free_residual = maximum(abs, view(residual, 1:cfg.free))
    reaction = residual[(cfg.free+1):end]
    return (;
        energy,
        charge = sum(charge),
        reaction,
        free_residual,
        certified_residual = Q(maximum(phase.residual)),
    )
end

"""
    cuda_toroidal_solid_electrostatic_host_diagnostics(st)

Copy the current and opening phases and measure their discrete energy,
charge and free-row/wall balance with exact arithmetic on stored data.
Return the latest opening and closing kick work and ballistic materialization
defect separately from the change in the P1 field energy.
"""
function _CH.cuda_toroidal_solid_electrostatic_host_diagnostics(st::_ResidentCUDASTES)
    s = _CH.cuda_toroidal_solid_electrostatic_host_snapshot(st)
    cfg, Q = s.configuration, _CH._exact_rational
    chart = [map(Q, p) for p in cfg.points]
    elements =
        [_CH._tsm_element(chart, nodes, Q(cfg.R0), Q(Float64(2pi))) for nodes in cfg.triangles]
    before, after = s.previous, s.state
    f0 = _cst_field_diagnostics(cfg, before, elements)
    f1 = _cst_field_diagnostics(cfg, after, elements)
    k0 = _cst_energy(cfg, s.populations, before.motion, [p.velocity for p in before.motion])
    k1 = _cst_energy(cfg, s.populations, before.motion, [p.kicked for p in after.motion]).energy
    k2 = _cst_energy(cfg, s.populations, after.motion, [p.drifted for p in after.motion]).energy
    k3 = _cst_energy(cfg, s.populations, after.motion, [p.velocity for p in after.motion])
    return (;
        s.time,
        s.step,
        s.last_dt,
        s.opening_time,
        kinetic_energy = k3.energy,
        field_energy = f1.energy,
        total_energy = k3.energy + f1.energy,
        toroidal_angular_momentum = k3.angular,
        particle_charge = k3.charge,
        deposited_charge = f1.charge,
        charge_materialization_defect = f1.charge - k3.charge,
        grounded_wall_reaction = f1.reaction,
        free_residual = f1.free_residual,
        certified_free_residual = f1.certified_residual,
        opening_kick_work = k1 - k0.energy,
        drift_materialization_work = k2 - k1,
        closing_kick_work = k3.energy - k2,
        field_energy_change = f1.energy - f0.energy,
        total_energy_change = k3.energy + f1.energy - k0.energy - f0.energy,
    )
end
