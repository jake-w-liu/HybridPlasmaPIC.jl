# Closed synchronous annular phase; raw and archive transports share this owner.
const _TAH_CHECKPOINT_KEYS = (
    :integrator,
    :schema,
    :configuration,
    :phase,
    :initialized,
    :species,
    :beta,
    :fields,
    :time,
    :step,
    :last_dt,
    :initial_energy,
    :controller_work,
    :stage_defect,
    :rk_defect,
    :last_report,
    :last_endpoint,
)
const _TAH_RF_CHECKPOINT_KEYS = (_TAH_CHECKPOINT_KEYS..., :rf_elapsed)
const _TAH_SCHEDULED_RF_CHECKPOINT_KEYS = (_TAH_RF_CHECKPOINT_KEYS..., :rf_opening)
# The saved configuration names the geometry, the walls and all sources. Earlier versions counted
# such options in the schema, up to 86016.
const _TAH_CHECKPOINT_SCHEMA = 86017
const _TAH_PARTICLE_KEYS = (:x, :v, :weight, :id, :tag, :q, :m)

# A saved state has a type of its own for each mesh, number of markers and set of options.
# Without @nospecialize, each of these types would compile the checks and the restart again.
function _tah_checkpoint_keys(@nospecialize(saved), @nospecialize(expected))
    saved isa NamedTuple && keys(saved) == expected ||
        throw(ArgumentError("annular checkpoint keys/schema do not match"))
    return nothing
end

# An entry that a state holds only with some options. get would be compiled for each type.
_tah_checkpoint_entry(@nospecialize(saved), name::Symbol, @nospecialize(default)) =
    isdefined(saved, name) ? getfield(saved, name) : default

function _tah_checkpoint_population(
    @nospecialize(saved),
    st::ToroidalAnnulusHybridPIC{T},
    index,
) where {T}
    _tah_checkpoint_keys(saved, _TAH_PARTICLE_KEYS)
    saved.x isa NTuple{3,Vector{T}} &&
        saved.v isa NTuple{3,Vector{T}} &&
        saved.weight isa Vector{T} &&
        saved.id isa Vector{UInt64} &&
        saved.tag isa Vector{UInt32} &&
        saved.q isa T &&
        saved.m isa T ||
        throw(ArgumentError("annular checkpoint population precision/ordinary storage differs"))
    population =
        ParticleSet{3,T}(saved.x, saved.v, saved.weight, saved.id, saved.tag, saved.q, saved.m)
    _tah_particle_storage(population, T)
    _tah_particle_values(population, st.mesh)
    nparticles(population) == st._counts[index] &&
        isequal((population.q, population.m), st._qm[index]) &&
        isequal(population.weight, st._weights[index]) ||
        throw(ArgumentError("annular checkpoint fixed population factors/count/weights differ"))
    all(d -> all(x -> 0 <= x < 1, population.x[d]), 2:3) ||
        throw(ArgumentError("annular saved turns must be half-open representatives"))
    return population
end

function _tah_checkpoint_arrays(@nospecialize(saved), populations)
    arrays = Any[saved.species, saved.beta..., _tah_field_arrays(saved.fields)...]
    for profile in saved.configuration.pressure_reservoir
        profile isa Matrix && push!(arrays, profile)
    end
    for population in populations
        append!(arrays, _tah_particle_arrays(population))
    end
    if isdefined(saved, :material_history)
        push!(arrays, saved.material_history.phases)
        append!(arrays, saved.material_history.phases)
        saved.last_report === nothing || push!(arrays, saved.last_report.events)
    end
    if isdefined(saved, :rf_feedback)
        projection = saved.configuration.rf_heating.projection
        push!(arrays, projection, saved.rf_feedback.samples)
        append!(arrays, projection)
        density = saved.rf_feedback.density
        density === nothing || push!(arrays, density)
    end
    if isdefined(saved, :ion_rf_phase)
        history = saved.ion_rf_phase
        heat = saved.configuration.ion_rf_heating
        if history isa Union{_TAHIonRFLivePhase,_TAHJointIonRFPhase}
            push!(arrays, heat.projection)
            append!(arrays, heat.projection)
            history isa _TAHJointIonRFPhase && push!(arrays, heat.receivers)
        else
            push!(arrays, heat.node_power)
        end
        _tah_ion_rf_phase_arrays!(arrays, history)
        heat.envelope === nothing || push!(arrays, heat.envelope.times, heat.envelope.gains)
    end
    return arrays
end

function _tah_checkpoint_live_graph(st)
    objects = IdDict{Any,Nothing}()
    arrays = AbstractArray[]
    function remember(value)
        (ismutable(value) || value isa AbstractArray) || return nothing
        if !haskey(objects, value)
            objects[value] = nothing
            value isa AbstractArray && push!(arrays, value)
        end
        return nothing
    end
    # Include nonlogical backing roles and every mutable scalar/metadata role,
    # including committed reports and retained plan children omitted from payload.
    record(value, logical, edges) = remember(value)
    _visit_checkpoint_objects(remember, st; backing = remember, record)
    foreach(remember, _tah_owned_arrays(st))
    return objects, arrays
end

function _tah_checkpoint_graph(@nospecialize(saved), st, arrays)
    _tah_independent(arrays)
    live_objects, live_arrays = _tah_checkpoint_live_graph(st)
    function require_independent(value)
        (ismutable(value) || value isa AbstractArray) || return nothing
        haskey(live_objects, value) &&
            throw(ArgumentError("incoming annular state retains live mutable storage or metadata"))
        if value isa AbstractArray
            any(a -> _particle_arrays_mightalias(value, a), live_arrays) && throw(
                ArgumentError(
                    "incoming annular state overlaps live public/private/geometry/plan storage",
                ),
            )
        end
        return nothing
    end
    # Historical rational receipts may share scalar values with each other;
    # they may never retain mutable scalar objects from the live destination.
    record(value, logical, edges) = require_independent(value)
    _visit_checkpoint_objects(require_independent, saved; backing = require_independent, record)
    return nothing
end

function _tah_checkpoint_layout(@nospecialize(saved), st::ToroidalAnnulusHybridPIC{T}) where {T}
    _tah_storage(st, st.owners; values = false)
    rf = st.rf_heating !== nothing
    scheduled = _tah_rf_schedule(st) !== nothing
    material = st.material !== nothing
    phase_keys = rf ? _TAH_RF_CHECKPOINT_KEYS : _TAH_CHECKPOINT_KEYS
    scheduled && (phase_keys = _TAH_SCHEDULED_RF_CHECKPOINT_KEYS)
    feedback = _tah_rf_feedback(st)
    feedback && (phase_keys = (phase_keys..., :rf_feedback))
    bath = _tah_has_pressure_bath(st)
    bath && (phase_keys = (phase_keys..., :pressure_bath))
    ions = st.ion_rf_heating !== nothing
    ions && (phase_keys = (phase_keys..., :ion_rf_phase))
    _tah_checkpoint_keys(saved, material ? (phase_keys..., :material_history) : phase_keys)
    saved.integrator === :toroidal_annulus_hybrid &&
        saved.schema === _TAH_CHECKPOINT_SCHEMA &&
        saved.phase === :synchronous_integer &&
        saved.initialized === true ||
        throw(ArgumentError("unsupported annular checkpoint family/schema/phase"))
    typeof(saved.configuration) === typeof(st._configuration) &&
        isequal(saved.configuration, st._configuration) || throw(
        ArgumentError("annular checkpoint fixed geometry/source/closure/boundary policy differs"),
    )
    report_type = _tah_material_report_type(st, T)
    (!scheduled || saved.rf_opening isa T) ||
        throw(ArgumentError("annular checkpoint RF opening time precision differs"))
    (!feedback || saved.rf_feedback isa _TAHRFFeedbackPhase) ||
        throw(ArgumentError("annular checkpoint RF feedback phase differs"))
    (!bath || saved.pressure_bath isa _TAHPressureBathPhase) ||
        throw(ArgumentError("annular checkpoint pressure bath phase differs"))
    (!ions || saved.ion_rf_phase isa _tah_ion_rf_phase_type(st.ion_rf_heating, T)) ||
        throw(ArgumentError("annular checkpoint ion RF phase differs"))
    saved.time isa T &&
        saved.step isa Int &&
        saved.last_dt isa T &&
        (saved.last_report === nothing || saved.last_report isa report_type) &&
        saved.last_endpoint isa ToroidalAnnulusStageReport{T} &&
        all(
            _sce_q_finite,
            (saved.initial_energy, saved.controller_work, saved.stage_defect, saved.rk_defect),
        ) || throw(ArgumentError("annular checkpoint phase/receipt/exact-ledger types differ"))
    history_type = _tah_material_history_type(st, T)
    (!material || saved.material_history isa history_type) ||
        throw(ArgumentError("annular checkpoint material phase differs"))
    saved.species isa Vector &&
        length(saved.species) == length(st.owners) &&
        all(index -> isassigned(saved.species, index), eachindex(saved.species)) ||
        throw(ArgumentError("annular checkpoint ordered population layout differs"))
    populations = _ElectrostaticHostParticle{3,T}[
        _tah_checkpoint_population(p, st, index) for (index, p) in enumerate(saved.species)
    ]
    material_history = _tah_checkpoint_entry(saved, :material_history, nothing)
    _tah_material_positions(st, material_history, populations)
    saved.beta isa NTuple{3,Array{T,3}} && typeof(saved.fields) === typeof(st.fields) ||
        throw(ArgumentError("annular checkpoint primary/derived field precision/storage differs"))
    _tah_checkpoint_keys(saved.fields, keys(st.fields))
    all(
            a -> size(a) == st.mesh.n && all(isfinite, a),
            (saved.beta..., _tah_field_arrays(saved.fields)...),
        ) &&
        all(>(zero(T)), saved.fields.n) &&
        all(>(zero(T)), saved.fields.ninv) &&
        all(>=(zero(T)), saved.fields.pe) || throw(
        ArgumentError(
            "annular saved fields need finite matching arrays with n > 0, ninv > 0 and pe >= 0",
        ),
    )
    _tah_checkpoint_graph(saved, st, _tah_checkpoint_arrays(saved, populations))
    return populations
end

function _tah_checkpoint_stage_graph(stage, @nospecialize(saved), populations, st)
    candidates = _tah_stage_arrays(stage)
    _tah_independent(candidates)
    sources = _tah_checkpoint_arrays(saved, populations)
    _, live = _tah_checkpoint_live_graph(st)
    for candidate in candidates
        any(a -> _particle_arrays_mightalias(candidate, a), sources) &&
            throw(ArgumentError("annular prepared committed shadow overlaps saved source roles"))
        any(a -> _particle_arrays_mightalias(candidate, a), live) &&
            throw(ArgumentError("annular prepared committed shadow overlaps live storage"))
    end
    return nothing
end

# The smallest positive value that can round to the recorded Float64
# (a limiting value when the recorded significand is odd).
_tah_rf_cell_lower(x) = (_exact_rational(prevfloat(x)) + _exact_rational(x)) / 2
_tah_rf_cell_upper(x) = _exact_rational(x) + _exact_rational(eps(x)) / 2
_tah_rf_cell_even(x) = iseven(reinterpret(UInt64, x))

function _tah_rf_sample_fits(sample, available)
    least = prod(_tah_rf_cell_lower, sample)
    return least < available || (least == available && all(_tah_rf_cell_even, sample))
end

# All sampled surfaces draw from one opening plasma. The sum of the
# samples is the projection through the sum of the rows. Accumulate the
# weights before taking the maximum so overlapping supports count once
# per observation, even for different electron and ion quadratures.
function _tah_rf_summed_peak(rows, volumes, sectors)
    weights = Dict{CartesianIndex{2},_CompositeQ}()
    z = zero(_CompositeQ)
    for row in rows, (node, w) in row
        weights[node] = get(weights, node, z) + w
    end
    return maximum(pair -> pair.second / volumes[pair.first], weights) / sectors
end

# With budget S a pair of averages belongs to S times the convex
# hull of (0,0) and the two row weights at each node divided by its
# ring volume. Compute the two monotone chains once per pair. Edges
# through the origin give the ratio bounds already checked below.
function _tah_rf_pair_edges!(points)
    sort!(points)
    edges = empty(points)
    chain = empty(points)
    for order in (eachindex(points), reverse(eachindex(points)))
        empty!(chain)
        for i in order
            p = points[i]
            !isempty(chain) && last(chain) == p && continue
            while length(chain) >= 2
                x, y = chain[end-1]
                u, v = chain[end]
                (u - x) * (p[2] - y) > (v - y) * (p[1] - x) && break
                pop!(chain)
            end
            push!(chain, p)
        end
        for i = 2:length(chain)
            x, y = chain[i-1]
            u, v = chain[i]
            area = x * v - y * u
            area > 0 && push!(edges, ((v - y) / area, (x - u) / area))
        end
    end
    return edges
end

# Each supported linear combination is a lower bound on the
# integral. Use its smallest value across both rounding intervals.
function _tah_rf_pair_minimum(limits, a, b, upper_a = a, upper_b = b)
    least = zero(_CompositeQ)
    for (u, v) in limits[5]
        value = u * (u < 0 ? upper_a : a) + v * (v < 0 ? upper_b : b)
        least = max(least, value)
    end
    return least
end

# Rows follow CartesianIndices order and have no repeated nodes. For a
# nonnegative field with integral S, its right minus left observation
# lies between S times the extrema of (right-left) / ring volume.
# Nonnegative fields also preserve any pointwise lower bound on
# one row as a multiple of the other. A missing weight gives zero.
function _tah_rf_difference_bounds(left, right, volumes, sectors)
    indices = LinearIndices(volumes)
    lo = hi = zero(_CompositeQ)
    left_min = right_min = one(_CompositeQ)
    points = [(lo, hi)]
    i = j = 1
    while i <= length(left) || j <= length(right)
        if j > length(right) ||
           (i <= length(left) && indices[left[i].first] < indices[right[j].first])
            node, weight = left[i]
            other = zero(_CompositeQ)
            delta = -weight
            right_min = zero(_CompositeQ)
            i += 1
        elseif i > length(left) || indices[right[j].first] < indices[left[i].first]
            node, delta = right[j]
            weight, other = zero(_CompositeQ), delta
            left_min = zero(_CompositeQ)
            j += 1
        else
            node, weight = left[i]
            other = right[j].second
            delta = other - weight
            if delta > 0 && left_min > 0
                left_min = min(left_min, weight / other)
            elseif delta < 0 && right_min > 0
                right_min = min(right_min, other / weight)
            end
            i += 1
            j += 1
        end
        ring = sectors * volumes[node]
        push!(points, (weight / ring, other / ring))
        value = delta / ring
        lo = min(lo, value)
        hi = max(hi, value)
    end
    return lo, hi, left_min, right_min, _tah_rf_pair_edges!(points)
end

function _tah_rf_proportions_fit(a, b, limits)
    return a >= limits[3] * b && b >= limits[4] * a
end

function _tah_rf_neighbor_inventory(
    st::ToroidalAnnulusHybridPIC{T},
    volumes,
    report,
    feedback,
    history,
    counts,
    pressure,
    cic,
    charge,
    erows,
    irows,
) where {T}
    Q = _exact_rational
    sectors = st.mesh.n[3]
    # Each receiver measures the same charge and electron pressure.
    # Retain both ends of the rounding intervals for signed differences.
    function check(a, b, limits)
        lo, hi, left_min, right_min = limits
        b[1] - a[2] <= hi * charge * cic &&
            b[2] - a[1] >= lo * charge * cic &&
            a[2] >= left_min * b[1] &&
            b[2] >= right_min * a[1] &&
            _tah_rf_pair_minimum(limits, a[1], b[1], a[2], b[2]) <= charge * cic ||
            throw(ArgumentError("annular Raycon opening density contrast exceeds the total charge"))
        b[3] - a[4] <= hi * pressure &&
            b[4] - a[3] >= lo * pressure &&
            a[4] >= left_min * b[3] &&
            b[4] >= right_min * a[3] &&
            _tah_rf_pair_minimum(limits, a[3], b[3], a[4], b[4]) <= pressure || throw(
            ArgumentError("annular Raycon opening pressure contrast exceeds the electron energy"),
        )
    end
    electron = NTuple{4,_CompositeQ}[]
    if !isempty(erows)
        heat = st.rf_heating
        unit = Q(heat.ray.units[1])
        scale = unit * Q(heat.ray.temperature)
        relative = Q(eps(T)) / 2
        absolute = Q(nextfloat(zero(T))) / 2
        for pair in feedback.samples
            low = max(
                zero(_CompositeQ),
                (_tah_rf_cell_lower(pair[1]) / unit - absolute) / (1 + relative),
            )
            high = (_tah_rf_cell_upper(pair[1]) / unit + absolute) / (1 - relative)
            push!(
                electron,
                (
                    low,
                    high,
                    prod(_tah_rf_cell_lower, pair) / scale,
                    prod(_tah_rf_cell_upper, pair) / scale,
                ),
            )
        end
        for j = 2:length(erows)
            bounds = _tah_rf_difference_bounds(erows[j-1], erows[j], volumes, sectors)
            check(electron[j-1], electron[j], bounds)
        end
    end
    isempty(irows) && return nothing
    heat, moments = st.ion_rf_heating, history.moments
    thermal = 2 * cic * report.before[1] / 3
    previous = ntuple(_ -> zero(_CompositeQ), 4)
    previous_thermal = zero(_CompositeQ)
    different = !isempty(erows) && erows != irows
    e = 1
    for j in eachindex(irows)
        if moments isa Matrix
            pe = moments[1, j]
            number = _tah_ion_rf_charge_number(heat.ray, moments, j)
            ion = sum(i -> moments[2i+1, j], eachindex(heat.ray.ion_populations))
        else
            number, ion, pe = moments[j]
        end
        current = (number, number, pe, pe)
        if j > 1
            bounds = _tah_rf_difference_bounds(irows[j-1], irows[j], volumes, sectors)
            check(previous, current, bounds)
            lo, hi = bounds
            if moments isa Matrix
                rise = fall = required = zero(_CompositeQ)
                for (i, (_, population)) in enumerate(heat.ray.ion_populations)
                    delta = moments[2i, j] - moments[2i, j-1]
                    available = counts[population] * cic
                    lo * available <= delta <= hi * available &&
                        _tah_rf_proportions_fit(moments[2i, j-1], moments[2i, j], bounds) &&
                        _tah_rf_pair_minimum(bounds, moments[2i, j-1], moments[2i, j]) <= available ||
                        throw(
                            ArgumentError("annular Raycon opening density contrast is impossible"),
                        )
                    a, b = moments[2i+1, j-1], moments[2i+1, j]
                    _tah_rf_proportions_fit(a, b, bounds) || throw(
                        ArgumentError("annular Raycon opening ion pressure contrast is impossible"),
                    )
                    required += _tah_rf_pair_minimum(bounds, a, b)
                    change = b - a
                    if change > 0
                        rise += change
                    else
                        fall += change
                    end
                end
                # Each rising pressure needs at least change / hi of
                # the thermal integral. Falling pressures use lo. These
                # demands draw on one kinetic energy and cannot cancel.
                if rise > 0 && fall < 0
                    lo < 0 < hi && rise / hi + fall / lo <= thermal || throw(
                        ArgumentError(
                            "annular Raycon opening ion pressure contrasts exceed kinetic energy",
                        ),
                    )
                end
                required <= thermal || throw(
                    ArgumentError(
                        "annular Raycon opening ion pressure contrasts exceed kinetic energy",
                    ),
                )
            end
            lo * thermal <= ion - previous_thermal <= hi * thermal &&
                _tah_rf_proportions_fit(previous_thermal, ion, bounds) &&
                _tah_rf_pair_minimum(bounds, previous_thermal, ion) <= thermal || throw(
                ArgumentError(
                    "annular Raycon opening ion pressure contrast exceeds kinetic energy",
                ),
            )
        end
        previous, previous_thermal = current, ion
        # Merge the ordered label lists. Check each adjacent pair in
        # their union as well as each receiver's own consecutive rows.
        if different
            labels = st.rf_heating.ray.labels
            while e <= length(erows) && labels[e] < heat.ray.labels[j]
                e += 1
            end
            for k in (e - 1, e)
                1 <= k <= length(erows) || continue
                erows[k] == irows[j] && continue
                bounds = _tah_rf_difference_bounds(erows[k], irows[j], volumes, sectors)
                check(electron[k], current, bounds)
            end
        end
    end
    return nothing
end

function _tah_rf_surface_inventory(
    st::ToroidalAnnulusHybridPIC{T},
    volumes,
    report,
    feedback,
    history,
    counts,
    pressure,
    cic,
    erows,
    irows,
) where {T}
    Q = _exact_rational
    peak(rows) = _tah_rf_summed_peak(rows, volumes, st.mesh.n[3])
    charge = sum(i -> Q(st._qm[i][1]) * counts[i], eachindex(counts))
    function shared(rows, number, pe)
        factor = peak(rows)
        number <= factor * charge * cic ||
            throw(ArgumentError("annular Raycon opening density exceeds the total charge"))
        pe <= factor * pressure ||
            throw(ArgumentError("annular Raycon opening pressure exceeds the electron energy"))
    end
    ne = pe = zero(_CompositeQ)
    if !isempty(erows)
        heat = st.rf_heating
        unit = Q(heat.ray.units[1])
        # Undo both rounding steps conservatively. Each row has unit
        # sum, so each adds at most half a subnormal tick of absolute
        # grid error, in addition to the relative rounding allowance.
        lower = sum(pair -> _tah_rf_cell_lower(first(pair)), feedback.samples) / unit
        absolute = length(erows) * Q(nextfloat(zero(T))) / 2
        ne = max(zero(_CompositeQ), (lower - absolute) / (1 + Q(eps(T)) / 2))
        pe =
            sum(pair -> prod(_tah_rf_cell_lower, pair), feedback.samples) /
            (unit * Q(heat.ray.temperature))
        length(erows) > 1 && shared(erows, ne, pe)
    end
    if !isempty(irows)
        heat, moments = st.ion_rf_heating, history.moments
        factor = peak(irows)
        if moments isa Matrix
            totals = vec(sum(moments; dims = 2))
            ion_pe = first(totals)
            ni = thermal = zero(_CompositeQ)
            for (i, (_, population)) in enumerate(heat.ray.ion_populations)
                totals[2i] <= factor * cic * counts[population] ||
                    throw(ArgumentError("annular Raycon opening density exceeds its population"))
                ni += Q(st._qm[population][1]) * totals[2i]
                thermal += totals[2i+1]
            end
        else
            ni, thermal, ion_pe = map(i -> sum(row -> row[i], moments), (1, 2, 3))
            ni <= factor * cic * counts[heat.population] ||
                throw(ArgumentError("annular Raycon opening density exceeds its population"))
        end
        ion_pe <= factor * pressure ||
            throw(ArgumentError("annular Raycon opening pressure exceeds the electron energy"))
        3thermal <= 2 * factor * cic * report.before[1] ||
            throw(ArgumentError("annular Raycon opening ion pressure exceeds kinetic energy"))
        if !isempty(erows) && erows != irows
            shared(Iterators.flatten((erows, irows)), ne + ni, pe + ion_pe)
        end
    end
    return _tah_rf_neighbor_inventory(
        st,
        volumes,
        report,
        feedback,
        history,
        counts,
        pressure,
        cic,
        charge,
        erows,
        irows,
    )
end

# A nonnegative field of total integral S has surface average at most
# S * max(w / (nt * V)). The opening fields are gone, but the previous
# report retains their energies and each population has fixed weights.
function _tah_rf_opening_inventory(
    st::ToroidalAnnulusHybridPIC{T},
    volumes,
    report,
    feedback,
    history,
) where {T}
    electrons = feedback !== nothing && !isempty(feedback.samples)
    ions = st.ion_rf_heating isa _TAHIonRFTraceSource && !isempty(history.moments)
    electrons || ions || return nothing
    Q = _exact_rational
    peak(row) = maximum(pair -> pair.second / volumes[pair.first], row) / st.mesh.n[3]
    pressure = (Q(st.closure.γ) - 1) * report.before[3]
    counts = map(_exact_float_sum, st._weights)
    # The material stencil uses exact complements. For ordinary CIC
    # each represented 1-f can raise the axis sum by at most eps(T)/2.
    rounding = Q(eps(T)) / 2
    cic = st.material === nothing ? (1 + rounding)^3 : one(_CompositeQ)
    if electrons
        heat = st.rf_heating
        unit = Q(heat.ray.units[1])
        scale = unit * Q(heat.ray.temperature)
        charge = sum(i -> Q(st._qm[i][1]) * counts[i], eachindex(counts))
        for (row, sample) in zip(heat.projection, feedback.samples)
            factor = peak(row)
            # The density is first rounded on the grid. Normalized
            # positive averaging preserves this absolute rounding bound.
            number = factor * charge * cic
            upper = number * (1 + rounding) + Q(nextfloat(zero(T))) / 2
            _tah_rf_sample_fits((first(sample),), upper * unit) ||
                throw(ArgumentError("annular Raycon opening density exceeds the total charge"))
            _tah_rf_sample_fits(sample, factor * pressure * scale) ||
                throw(ArgumentError("annular Raycon opening pressure exceeds the electron energy"))
        end
    end
    if ions
        heat, moments = st.ion_rf_heating, history.moments
        for (j, row) in enumerate(heat.projection)
            factor = peak(row)
            if moments isa Matrix
                pe = moments[1, j]
                thermal = zero(_CompositeQ)
                for (i, (_, population)) in enumerate(heat.ray.ion_populations)
                    moments[2i, j] <= factor * cic * counts[population] || throw(
                        ArgumentError("annular Raycon opening density exceeds its population"),
                    )
                    thermal += moments[2i+1, j]
                end
            else
                number, thermal, pe = moments[j]
                number <= factor * cic * counts[heat.population] ||
                    throw(ArgumentError("annular Raycon opening density exceeds its population"))
            end
            pe <= factor * pressure ||
                throw(ArgumentError("annular Raycon opening pressure exceeds the electron energy"))
            # Removing each local bulk velocity cannot increase energy.
            3thermal <= 2 * factor * cic * report.before[1] ||
                throw(ArgumentError("annular Raycon opening ion pressure exceeds kinetic energy"))
        end
    end
    erows = electrons ? st.rf_heating.projection : ()
    irows = ions ? st.ion_rf_heating.projection : ()
    if length(erows) > 1 || length(irows) > 1 || (electrons && ions && erows != irows)
        _tah_rf_surface_inventory(
            st,
            volumes,
            report,
            feedback,
            history,
            counts,
            pressure,
            cic,
            erows,
            irows,
        )
    end
    return nothing
end

# Electron feedback records the density and temperature rounded
# separately to Float64. For positive values the product interval
# follows from the two rounding cells. Both endpoints require even
# significands. eps(x) also gives the upper spacing at floatmax.
function _tah_rf_pressure_matches(sample, scaled)
    lo, hi = prod(_tah_rf_cell_lower, sample), prod(_tah_rf_cell_upper, sample)
    lo < scaled < hi && return true
    return (scaled == lo || scaled == hi) && all(_tah_rf_cell_even, sample)
end

# The ion sample uses exact charge moments. The electron source first
# rounds the positive nodal charge densities to the grid precision.
# Averaging with positive weights of sum one preserves the relative
# error bound plus half a subnormal spacing. Allow the final rounding
# to Float64 in SI units as well.
function _tah_rf_density_matches(::Type{T}, density, number, unit, thermal = nothing) where {T}
    Q = _exact_rational
    radius = (Q(eps(T)) * number + Q(nextfloat(zero(T)))) * unit / 2
    lo = max(_tah_rf_cell_lower(density), number * unit - radius)
    hi = min(_tah_rf_cell_upper(density), number * unit + radius)
    # The same projected density x must also give the recorded temperature
    # by rounding pressure / x. The two marginal checks can each admit a
    # different part of the density cell while sharing no possible x.
    if thermal !== nothing
        temperature, pressure = thermal
        lo = max(lo, pressure / _tah_rf_cell_upper(temperature))
        hi = min(hi, pressure / _tah_rf_cell_lower(temperature))
    end
    lo < hi && return true
    lo == hi && _from_exact(Float64, lo) == density || return false
    return thermal === nothing || _from_exact(Float64, last(thermal) / lo) == first(thermal)
end

# Both live launches sample the same opening plasma. A ray can miss
# the entire blend region, so separate exact trace replays alone can
# accept conflicting data. Only compare identical quadrature rows.
function _tah_rf_shared_opening(electron::_AnnulusRFFeedback{T}, phase, ion, history) where {T}
    moments = history.moments
    (isempty(phase.samples) || isempty(moments)) && return nothing
    unit = _exact_rational(electron.ray.units[1])
    scale = unit * _exact_rational(electron.ray.temperature)
    index =
        electron.projection == ion.projection ? nothing :
        Dict(row => i for (i, row) in enumerate(electron.projection))
    for (j, row) in enumerate(ion.projection)
        i = index === nothing ? j : get(index, row, 0)
        iszero(i) && continue
        pressure = moments isa Matrix ? moments[1, j] : moments[j][3]
        scaled = scale * pressure
        _tah_rf_pressure_matches(phase.samples[i], scaled) ||
            throw(ArgumentError("annular Raycon receivers disagree on opening electron pressure"))
        number = moments isa Matrix ? _tah_ion_rf_charge_number(ion.ray, moments, j) : moments[j][1]
        density, temperature = phase.samples[i]
        _tah_rf_density_matches(T, density, number, unit, (temperature, scaled)) ||
            throw(ArgumentError("annular Raycon receivers disagree on opening electron density"))
    end
    return nothing
end

# At step two the preceding endpoint energy is still known. The first
# ion kick was the final velocity update, after both material halves if
# present. Its stored gain cannot exceed that endpoint's kinetic energy.
function _tah_ion_rf_first_work(::Type{T}, heat, history, species, kinetic) where {T}
    Q = _exact_rational
    joint = history isa _TAHJointIonRFPhase
    phases = joint ? history.receivers : (_tah_ion_rf_receiver(history),)
    u = Q(eps(T)) / 2
    tiny = 3 * Q(floatmin(T))^2
    stored = energy = required = zero(_CompositeQ)
    for (i, phase) in enumerate(phases)
        work = phase.opening_work
        iszero(work.ideal) && continue
        row = joint ? heat.receivers[i].population : heat.population
        pop = species[row]
        # Replay has already established at least two nonzero weights.
        mass = Q(pop.m) * _exact_float_sum(pop.weight)
        absolute = mass * tiny
        # Round each exact component y to v. If v is normal, |y-v| <= u|v|
        # and |y²-v²| <= (2u+u²)v². Otherwise both are bounded by floatmin.
        # Each receiver has to supply its own final kinetic energy. Its
        # stored work and both rounding errors constrain that same energy.
        residual = abs(work.stored - work.ideal)
        minimum_energy = max(work.stored, (residual - absolute / 2) / (2u + u^2))
        # Cauchy-Schwarz uses the mass of this receiver alone.
        impulse = sum(abs2, work.momentum) / mass
        stored += work.stored
        energy += minimum_energy
        required += max(minimum_energy, (impulse - absolute) / (2 * u^2))
    end
    stored <= kinetic ||
        throw(ArgumentError("annular ion RF stored work exceeds the opening kinetic energy"))
    energy <= kinetic ||
        throw(ArgumentError("annular ion RF first work exceeds the velocity rounding bound"))
    required <= kinetic ||
        throw(ArgumentError("annular ion RF first momentum exceeds the velocity rounding bound"))
    return nothing
end

function _tah_validate_checkpoint_locked(
    @nospecialize(saved),
    st::ToroidalAnnulusHybridPIC{T},
) where {T}
    populations = _tah_checkpoint_layout(saved, st)
    metric = _tah_metric(st.mesh)
    reservoirs = _tah_reservoirs(st, populations, saved.beta, saved.fields.pe, metric)
    rf_elapsed = _tah_checkpoint_entry(saved, :rf_elapsed, zero(_CompositeQ))
    pressure_bath = _tah_checkpoint_entry(saved, :pressure_bath, nothing)
    ion_rf_phase = _tah_checkpoint_entry(saved, :ion_rf_phase, nothing)
    _tah_phase(
        st,
        metric,
        reservoirs,
        saved.initialized,
        saved.time,
        saved.step,
        saved.last_dt,
        saved.initial_energy,
        saved.controller_work,
        saved.stage_defect,
        saved.rk_defect,
        saved.last_report,
        saved.last_endpoint,
        rf_elapsed;
        rf_opening = _tah_checkpoint_entry(saved, :rf_opening, zero(T)),
        rf_feedback = _tah_checkpoint_entry(saved, :rf_feedback, nothing),
        pressure_bath,
        ion_rf_phase,
        material_history = _tah_checkpoint_entry(saved, :material_history, nothing),
    )
    if _tah_rf_feedback(st) && st.ion_rf_heating isa _TAHIonRFTraceSource
        _tah_rf_shared_opening(st.rf_heating, saved.rf_feedback, st.ion_rf_heating, ion_rf_phase)
    end
    _tah_rf_opening_inventory(
        st,
        metric.volumes,
        saved.last_report,
        _tah_checkpoint_entry(saved, :rf_feedback, nothing),
        ion_rf_phase,
    )
    if st.material !== nothing && saved.last_report !== nothing
        _tah_material_replay(
            st,
            saved.material_history,
            saved.last_report.events,
            saved.last_dt,
            saved.step,
            populations,
        )
    end
    _tah_ion_rf_replay(st, ion_rf_phase, saved.time, saved.step, saved.last_dt, populations)
    if saved.step == 2 && ion_rf_phase !== nothing
        _tah_ion_rf_first_work(
            T,
            st.ion_rf_heating,
            ion_rf_phase,
            populations,
            saved.last_report.before[1],
        )
    end
    stage = _tah_make_stage(populations, saved.beta, saved.fields.pe, T)
    _tah_checkpoint_stage_graph(stage, saved, populations, st)
    refreshed = _tah_rhs!(
        st.work.endpoint_rate,
        st,
        stage,
        saved.last_dt,
        _tah_rf_instant_gain(st, saved.time, rf_elapsed),
        metric,
        _tah_bath_energy(pressure_bath);
        stored_E = saved.fields.E,
    )
    _tah_refresh(saved.fields, st.work.fields, st.refresh_rtol)
    _tah_endpoint_receipt(
        saved.last_endpoint,
        refreshed,
        saved.fields,
        st,
        metric,
        _tah_bath_energy(pressure_bath),
    )
    return stage
end

# Canonical raw/archive writers invoke this under their caller's operation guard.
# Acquiring here would recursively reject save/archive after successful capture.
function _validate_checkpoint_state(@nospecialize(saved), st::ToroidalAnnulusHybridPIC)
    _tah_validate_checkpoint_locked(saved, st)
    return nothing
end

function _tah_checkpoint_snapshot_locked(st::ToroidalAnnulusHybridPIC, species)
    # Each caller validates the detached state under the same lock. Rebuild
    # its endpoint there, once, after checking the original live bindings.
    _tah_live_phase(st, species)
    species = st.owners
    # One complete detach also separates the BigInt children of exact reports
    # and ledgers. No captured mutable leaf remains a live simulation reference.
    rf = st.rf_heating !== nothing
    state = (
        integrator = :toroidal_annulus_hybrid,
        schema = _TAH_CHECKPOINT_SCHEMA,
        configuration = st._configuration,
        phase = :synchronous_integer,
        initialized = st.initialized,
        species = [
            (x = p.x, v = p.v, weight = p.weight, id = p.id, tag = p.tag, q = p.q, m = p.m) for
            p in species
        ],
        beta = st.beta,
        fields = st.fields,
        time = st.time,
        step = st.step,
        last_dt = st.last_dt,
        initial_energy = st.initial_energy,
        controller_work = st.controller_work,
        stage_defect = st.stage_defect,
        rk_defect = st.rk_defect,
        last_report = st.last_report,
        last_endpoint = st.last_endpoint,
    )
    rf && (state = merge(state, (rf_elapsed = st.rf_elapsed,)))
    _tah_rf_schedule(st) === nothing || (state = merge(state, (rf_opening = st.rf_opening,)))
    _tah_rf_feedback(st) && (state = merge(state, (rf_feedback = st.rf_feedback,)))
    _tah_has_pressure_bath(st) && (state = merge(state, (pressure_bath = st.pressure_bath,)))
    st.ion_rf_heating === nothing || (state = merge(state, (ion_rf_phase = st.ion_rf_phase,)))
    st.material === nothing || (state = merge(state, (material_history = st.material.history,)))
    return deepcopy(state)
end

function _tah_restore_checkpoint_locked!(
    st::ToroidalAnnulusHybridPIC{T},
    species,
    @nospecialize(incoming),
) where {T}
    _tah_storage(st, species; values = false)
    # The original graph must reject before deepcopy can conceal its aliases.
    _tah_checkpoint_layout(incoming, st)
    saved = deepcopy(incoming)
    stage = _tah_validate_checkpoint_locked(saved, st)
    if _tah_rf_feedback(st)
        _tah_rf_feedback_replay(st.mesh, st.rf_heating, saved.rf_feedback)
    end
    return _tah_publish!(
        st,
        stage,
        saved.fields,
        saved.time,
        saved.step,
        saved.last_dt,
        saved.initial_energy,
        saved.controller_work,
        saved.stage_defect,
        saved.rk_defect,
        saved.last_report,
        saved.last_endpoint,
        _tah_checkpoint_entry(saved, :rf_elapsed, zero(_CompositeQ));
        rf_opening = _tah_checkpoint_entry(saved, :rf_opening, zero(T)),
        rf_feedback = _tah_checkpoint_entry(saved, :rf_feedback, nothing),
        pressure_bath = _tah_checkpoint_entry(saved, :pressure_bath, nothing),
        ion_rf_phase = _tah_checkpoint_entry(saved, :ion_rf_phase, nothing),
        provenance = true,
        material_history = _tah_checkpoint_entry(saved, :material_history, nothing),
    )
end

function _checkpoint_state(st::ToroidalAnnulusHybridPIC, species::AbstractVector = st.owners)
    _tah_acquire(st)
    try
        saved = _tah_checkpoint_snapshot_locked(st, species)
        _validate_checkpoint_state(saved, st)
        return saved
    finally
        _tah_release(st)
    end
end

function _restore_checkpoint_state!(
    st::ToroidalAnnulusHybridPIC,
    species::AbstractVector,
    @nospecialize(incoming),
)
    _tah_acquire(st)
    try
        return _tah_restore_checkpoint_locked!(st, species, incoming)
    finally
        _tah_release(st)
    end
end
_restore_checkpoint_state!(st::ToroidalAnnulusHybridPIC, @nospecialize(incoming)) =
    _restore_checkpoint_state!(st, st.owners, incoming)

"Atomically save a complete synchronous annular phase through the canonical writer."
function save_checkpoint(
    path::AbstractString,
    st::ToroidalAnnulusHybridPIC,
    species::AbstractVector = st.owners,
)
    _tah_acquire(st)
    try
        return _save_checkpoint(path, st, _tah_checkpoint_snapshot_locked(st, species))
    finally
        _tah_release(st)
    end
end

function load_checkpoint!(
    st::ToroidalAnnulusHybridPIC,
    species::AbstractVector,
    path::AbstractString,
)
    _tah_acquire(st)
    try
        return _tah_restore_checkpoint_locked!(st, species, deserialize(path))
    finally
        _tah_release(st)
    end
end
load_checkpoint!(st::ToroidalAnnulusHybridPIC, path::AbstractString) =
    load_checkpoint!(st, st.owners, path)

function archive_run(
    path::AbstractString,
    st::ToroidalAnnulusHybridPIC,
    species::AbstractVector = st.owners;
    rng_seed::Integer = 0,
    normalization::AbstractString = "Omega_ci; toroidal annulus logical x, Cartesian v; e=mu0=1",
    boundary_desc::AbstractString = if st.material === nothing
        "conducting walls; electron-pressure reservoirs; stage-domain ions"
    elseif _tah_mixed_rotating(_tah_mixed_walls(st))
        "conducting walls; electron-pressure reservoirs; independent rotating ion wall laws"
    elseif _tah_mixed_walls(st) !== nothing
        "conducting walls; electron-pressure reservoirs; independent stationary ion wall laws"
    elseif _tah_rotating_thermal(st)
        "conducting walls; electron-pressure reservoirs; rotating diffuse thermal ions"
    elseif _tah_thermal_enabled(st)
        "conducting walls; electron-pressure reservoirs; diffuse thermal ions"
    elseif _tah_restitution_enabled(st)
        "conducting walls; electron-pressure reservoirs; stationary ion restitution"
    else
        "conducting walls; electron-pressure reservoirs; stationary specular ions"
    end,
    kwargs...,
)
    _tah_acquire(st)
    try
        return _archive_run(
            path,
            st,
            _tah_checkpoint_snapshot_locked(st, species);
            rng_seed,
            normalization,
            boundary_desc,
            kwargs...,
        )
    finally
        _tah_release(st)
    end
end

function load_archive!(st::ToroidalAnnulusHybridPIC, species::AbstractVector, path::AbstractString)
    _tah_acquire(st)
    try
        loaded = load_run(path)
        return _tah_restore_checkpoint_locked!(st, species, loaded.state)
    finally
        _tah_release(st)
    end
end
load_archive!(st::ToroidalAnnulusHybridPIC, path::AbstractString) =
    load_archive!(st, st.owners, path)
