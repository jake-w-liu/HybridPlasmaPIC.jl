const _AGKQ = _CompositeQ
const _AGKPoint = NTuple{3,_AGKQ}
const _AGKSample = @NamedTuple{leaf::Int, point::_AGKPoint}
const _AGKAddress = Tuple{Int,NTuple{3,Int}}
const _AGK_BITS = Tuple(_camr_bits(Val(3)))
const _AGKFieldEnergy = @NamedTuple{polarization::_AGKQ, vacuum::_AGKQ, field::_AGKQ}
const _AGKKinetic = @NamedTuple{parallel::_AGKQ, perpendicular::_AGKQ, momentum::_AGKQ}

struct _AGKSpecies{T}
    charge::T
    mass::T
    mu::Vector{T}
    weight::Vector{T}
    id::Vector{UInt64}
    tag::Vector{UInt32}
    weighted_charge::Vector{_AGKQ}
    weighted_mass::Vector{_AGKQ}
    radii::Vector{_AGKQ}
    perpendicular::_AGKQ
end

struct _AGKPlan{T,M,O}
    mesh::M
    operator::O
    perpendicular::Vector{Matrix{_AGKQ}}
    perpendicular_index::Vector{Int}
    lengths::_AGKPoint

    function _AGKPlan(
        mesh::CartesianAMRHierarchy{3,T},
        operator::O,
        perpendicular::Vector{Matrix{_AGKQ}},
        perpendicular_index::Vector{Int},
        lengths::_AGKPoint,
    ) where {T,O}
        return new{T,typeof(mesh),O}(mesh, operator, perpendicular, perpendicular_index, lengths)
    end
end

struct _AGKField{T}
    phi::Vector{T}
    raw::Vector{_AGKQ}
    source::Vector{_AGKQ}
    residual::Vector{_AGKQ}
    leaf_charge::Vector{_AGKQ}
    leaf_absolute_charge::Vector{_AGKQ}
    leaf_samples::Vector{Int}
    report::AdaptiveCompositeESSolveReport{T}
    energy::_AGKFieldEnergy
end

function _agk_plan(mesh::CartesianAMRHierarchy{3}, configuration)
    eps0, chi = configuration.permittivity, configuration.chi
    tensor = (eps0 + chi, eps0 + chi, eps0)
    material = _acq_material_regions(mesh, tensor)
    zero_gradient = ntuple(_ -> zero(_AGKQ), 3)
    operator = _acq_data(mesh, zero_gradient, nothing, material)
    cache = Dict{_AGKPoint,Int}()
    perpendicular = Matrix{_AGKQ}[]
    perpendicular_index = map(eachindex(mesh.addresses)) do cell
        width = map(-, mesh.upper[cell], mesh.lower[cell])
        return get!(cache, width) do
            push!(perpendicular, _acq_element(mesh.lower[cell], mesh.upper[cell], 1:2))
            length(perpendicular)
        end
    end
    return _AGKPlan(
        mesh,
        operator,
        perpendicular,
        perpendicular_index,
        map(_exact_rational, mesh.L),
    )
end

function _agk_static(p::GyrocentreSet{T}, B) where {T}
    Q = _exact_rational
    charge, mass = Q(p.q), Q(p.m)
    weighted_charge = [charge * Q(w) for w in p.weight]
    weighted_mass = [mass * Q(w) for w in p.weight]
    radii = [Q(_sg_radius(T, p.q, p.m, B, mu)) for mu in p.mu]
    perpendicular =
        Q(B) * sum(i -> Q(p.mu[i]) * Q(p.weight[i]), eachindex(p.mu); init = zero(_AGKQ))
    return _AGKSpecies(
        p.q,
        p.m,
        copy(p.mu),
        copy(p.weight),
        copy(p.id),
        copy(p.tag),
        weighted_charge,
        weighted_mass,
        radii,
        perpendicular,
    )
end

function _agk_quadrature(::Type{T}, nring) where {T}
    return map(0:(nring-1)) do i
        s, c = sincospi(2 * (Float64(i) / Float64(nring)))
        return (_exact_rational(T(c)), _exact_rational(T(s)))
    end
end

@inline function _agk_ring_sample(plan, center, radius, phase)
    x = (
        mod(center[1] + radius * phase[1], plan.lengths[1]),
        mod(center[2] + radius * phase[2], plan.lengths[2]),
        center[3],
    )
    return (leaf = _camr_locate(plan.mesh, x), point = x)
end

function _agk_deposit_point!(raw, mesh, sample, charge)
    cell, x = sample.leaf, sample.point
    lo, hi = mesh.lower[cell], mesh.upper[cell]
    fraction = map((p, i, j) -> (p - i) / (j - i), x, lo, hi)
    weights = map(f -> (1 - f, f), fraction)
    for (bit, v) in zip(_AGK_BITS, mesh.corners[cell])
        raw[v] += charge * weights[1][bit[1]+1] * weights[2][bit[2]+1] * weights[3][bit[3]+1]
    end
    return nothing
end

function _agk_source(st, plan, phase; retain_samples = false)
    mesh, quad = plan.mesh, st.quadrature
    raw = zeros(_AGKQ, length(mesh.vertices))
    leaf_charge = zeros(_AGKQ, length(mesh.addresses))
    leaf_absolute_charge = similar(leaf_charge)
    fill!(leaf_absolute_charge, zero(_AGKQ))
    leaf_samples = zeros(Int, length(mesh.addresses))
    sample_sets =
        retain_samples ? [Vector{Vector{_AGKSample}}(undef, length(p.mu)) for p in st.fixed] :
        nothing
    Q = _exact_rational
    for (s, (p, motion)) in enumerate(zip(st.fixed, phase))
        for i in eachindex(p.mu)
            coordinate = ntuple(d -> mod(Q(motion.X[d][i]), plan.lengths[d]), 3)
            radius = p.radii[i]
            count = iszero(radius) ? 1 : length(quad)
            charge = p.weighted_charge[i] / count
            if retain_samples
                sample_sets[s][i] = Vector{_AGKSample}(undef, count)
            end
            for k = 1:count
                sample = _agk_ring_sample(plan, coordinate, radius, quad[k])
                retain_samples && (sample_sets[s][i][k] = sample)
                leaf = sample.leaf
                leaf_samples[leaf] = Base.checked_add(leaf_samples[leaf], 1)
                if !iszero(charge)
                    _agk_deposit_point!(raw, mesh, sample, charge)
                    leaf_charge[leaf] += charge
                    leaf_absolute_charge[leaf] += abs(charge)
                end
            end
        end
    end
    source = zeros(_AGKQ, length(mesh.masters))
    for (q, row) in zip(raw, mesh.rows)
        iszero(q) && continue
        for (master, weight) in row
            source[master] += weight * q
        end
    end
    iszero(sum(source)) &&
        iszero(sum(raw)) &&
        iszero(sum(leaf_charge)) &&
        sum(leaf_absolute_charge) == st.configuration.inventory.absolute_charge || throw(
        ArgumentError(
            "adaptive gyrokinetic ring deposition did not preserve the exact signed inventory",
        ),
    )
    return (; source, leaf_charge, leaf_absolute_charge, leaf_samples, sample_sets)
end

_agk_dot(x, y) = sum(i -> x[i] * y[i], eachindex(x); init = zero(_AGKQ))

function _agk_energy_field(plan, raw, u, form_value, chi)
    mesh = plan.mesh
    field = _agk_dot(u, form_value) / 2
    perpendicular = zero(_AGKQ)
    for k in eachindex(mesh.addresses)
        stencil = plan.perpendicular[plan.perpendicular_index[k]]
        vertices = mesh.corners[k]
        for i in eachindex(vertices)
            inner = zero(_AGKQ)
            for j in eachindex(vertices)
                inner += stencil[i, j] * raw[vertices[j]]
            end
            perpendicular += raw[vertices[i]] * inner
        end
    end
    polarization = chi * perpendicular / 2
    vacuum = field - polarization
    field >= 0 && polarization >= 0 && vacuum >= 0 ||
        throw(ArgumentError("adaptive gyrokinetic Q1 field energy split is not positive"))
    return (; polarization, vacuum, field)
end

function _agk_field(st, plan, phase; retain_samples = false)
    cfg = st.configuration
    deposited = _agk_source(st, plan, phase; retain_samples)
    phi, report = _acq_solve(plan.operator, deposited.source, cfg.rtol, cfg.atol, cfg.maxiter)
    u = _acq_master_potential(plan.mesh, phi)
    raw = _acq_expand(plan.mesh, u)
    value = _acq_apply(plan.operator, u)
    residual = value - deposited.source
    energy = _agk_energy_field(plan, raw, u, value, cfg.chi)
    field = _AGKField(
        phi,
        raw,
        deposited.source,
        residual,
        deposited.leaf_charge,
        deposited.leaf_absolute_charge,
        deposited.leaf_samples,
        report,
        energy,
    )
    return field, deposited.sample_sets
end

function _agk_kinetic(st, phase)
    parallel = perpendicular = momentum = zero(_AGKQ)
    Q = _exact_rational
    for (p, motion) in zip(st.fixed, phase)
        perpendicular += p.perpendicular
        for i in eachindex(p.mu)
            velocity = Q(motion.vpar[i])
            mv = p.weighted_mass[i] * velocity
            momentum += mv
            parallel += mv * velocity / 2
        end
    end
    return (; parallel, perpendicular, momentum)
end

_agk_kinetic_total(k) = k.parallel + k.perpendicular
_agk_energy(field, kinetic) = field.energy.field + _agk_kinetic_total(kinetic)

function _agk_force(mesh, raw, samples)
    sumE = ntuple(_ -> zero(_AGKQ), 3)
    for point in samples
        E = _acq_field(mesh, raw, point.leaf, point.point)
        sumE = map(+, sumE, E)
    end
    return map(x -> x / length(samples), sumE)
end

function _agk_rhs!(rates, st, plan::_AGKPlan{T}, phase, raw, sample_sets) where {T}
    B = _exact_rational(st.configuration.B0)
    Q = _exact_rational
    power = zero(_AGKQ)
    for (out, p, motion, rings) in zip(rates, st.fixed, phase, sample_sets)
        qm = Q(p.charge) / Q(p.mass)
        for i in eachindex(p.mu)
            Ex, Ey, Ez = _agk_force(plan.mesh, raw, rings[i])
            exact = (Ey / B, -Ex / B, qm * Ez)
            rate = map(x -> _from_exact(T, x), exact)
            all(isfinite, rate) && all(k -> iszero(exact[k]) || !iszero(rate[k]), 1:3) || throw(
                ArgumentError("adaptive gyrokinetic characteristic exceeds represented range"),
            )
            v = motion.vpar[i]
            out.X[1][i], out.X[2][i], out.X[3][i] = rate[1], rate[2], v
            out.vpar[i] = rate[3]
            power += p.weighted_charge[i] * Q(v) * Ez
        end
    end
    return power
end
