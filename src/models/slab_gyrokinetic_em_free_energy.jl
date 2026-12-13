const _SlabFreeQ = Rational{BigInt}

const _SlabFreePhase = @NamedTuple{
    parallel::_SlabFreeQ,
    perpendicular::_SlabFreeQ,
    polarization::_SlabFreeQ,
    electric::_SlabFreeQ,
    magnetic::_SlabFreeQ,
    relative_entropy::Tuple{Vararg{_SlabFreeQ}},
    particle_free_energy::_SlabFreeQ,
}

const _SlabFreeBudget = @NamedTuple{
    before::_SlabFreePhase,
    after_opening::_SlabFreePhase,
    before_closing::_SlabFreePhase,
    after::_SlabFreePhase,
}

struct _SlabFreeOpening{T}
    X::Vector{NTuple{3,Vector{T}}}
    canonical::Vector{Vector{T}}
    mu::Vector{Vector{T}}
    phi::Array{T,3}
    apar::Array{T,3}
end

struct _SlabFreeHistory{T}
    initial::_SlabFreePhase
    latest::_SlabFreeBudget
    opening::Union{Nothing,_SlabFreeOpening{T}}
end

struct _SlabFreeEnergy{T}
    temperatures::Tuple{Vararg{T}}
    drifts::Tuple{Vararg{T}}
    parallel_edges::Tuple{Vararg{Float64}}
    moment_edges::Tuple{Vararg{Float64}}
    parallel_cuts::Vector{_SlabFreeQ}
    moment_cuts::Vector{_SlabFreeQ}
    parallel_probability::Vector{_SlabFreeQ}
    moment_probability::Vector{_SlabFreeQ}
    histogram::Dict{NTuple{5,Int},_SlabFreeQ}
    history::Base.RefValue{Union{Nothing,_SlabFreeHistory{T}}}
end

function _sg_free_sequence(values, name)
    values isa Union{Tuple,AbstractVector} && all(v -> v isa Real, values) ||
        throw(ArgumentError("gyrokinetic free energy requires real $name in a tuple or vector"))
    values isa AbstractVector && Base.require_one_based_indexing(values)
    return values
end

# Evaluate Gaussian interval probabilities in complementary tails. Near the
# centre use erf differences directly, retaining narrow bins next to zero.
function _sg_free_normal_integral(x, root_two::BigFloat, complement)
    bits = precision(root_two)
    input = BigFloat(abs(x); precision = bits)
    argument = BigFloat(0; precision = bits)
    result = BigFloat(0; precision = bits)
    nearest = Base.MPFR.MPFRRoundNearest
    ccall(
        (:mpfr_div, Base.MPFR.libmpfr),
        Cint,
        (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode),
        argument,
        input,
        root_two,
        nearest,
    )
    if complement
        ccall(
            (:mpfr_erfc, Base.MPFR.libmpfr),
            Cint,
            (Ref{BigFloat}, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode),
            result,
            argument,
            nearest,
        )
        displayed = ccall(
            (:mpfr_get_d, Base.MPFR.libmpfr),
            Cdouble,
            (Ref{BigFloat}, Base.MPFR.MPFRRoundingMode),
            result,
            nearest,
        )
        displayed > 0 || throw(ArgumentError("gyrokinetic Gaussian reference tail is out of range"))
    else
        ccall(
            (:mpfr_erf, Base.MPFR.libmpfr),
            Cint,
            (Ref{BigFloat}, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode),
            result,
            argument,
            nearest,
        )
    end
    return _exact_rational(result) / 2
end

function _sg_free_gaussian_bin(lo, hi, root_two)
    if hi <= 0
        return _sg_free_gaussian_bin(-hi, -lo, root_two)
    end
    if lo < 0
        return (isinf(lo) ? 1 // 2 : _sg_free_normal_integral(lo, root_two, false)) +
               (isinf(hi) ? 1 // 2 : _sg_free_normal_integral(hi, root_two, false))
    end
    isinf(hi) && return _sg_free_normal_integral(lo, root_two, true)
    hi <= 1 && return _sg_free_normal_integral(hi, root_two, false) -
           _sg_free_normal_integral(lo, root_two, false)
    return _sg_free_normal_integral(lo, root_two, true) -
           _sg_free_normal_integral(hi, root_two, true)
end

function _sg_free_probabilities(edges, moments)
    # 160 fixed bits leave ample precision for differences of adjacent binary64
    # cuts. All MPFR operations set their destination precision explicitly.
    two = BigFloat(2; precision = 160)
    root_two = BigFloat(0; precision = precision(two))
    ccall(
        (:mpfr_sqrt, Base.MPFR.libmpfr),
        Cint,
        (Ref{BigFloat}, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode),
        root_two,
        two,
        Base.MPFR.MPFRRoundNearest,
    )
    parallel_bins = (-Inf, edges..., Inf)
    moment_bins = (0.0, moments..., Inf)
    parallel = _SlabFreeQ[
        _sg_free_gaussian_bin(parallel_bins[i], parallel_bins[i+1], root_two) for
        i = 1:(length(parallel_bins)-1)
    ]
    perpendicular = _SlabFreeQ[
        _exact_rational(exp(-moment_bins[i]) * -expm1(moment_bins[i] - moment_bins[i+1])) for
        i = 1:(length(moment_bins)-1)
    ]
    all(p -> p > 0 && _from_exact(Float64, p) > 0, parallel) && all(>(0), perpendicular) ||
        throw(ArgumentError("gyrokinetic Maxwellian reference has an unresolved bin mass"))
    # Normalize the represented marginals exactly before forming joint bins.
    return parallel ./ sum(parallel), perpendicular ./ sum(perpendicular)
end

function _sg_free_setup(::Type{T}, config, owners) where {T}
    config === nothing && return nothing
    config isa NamedTuple &&
        all(k -> haskey(config, k), (:temperatures, :parallel_edges, :moment_edges)) &&
        all(k -> k in (:temperatures, :drifts, :parallel_edges, :moment_edges), keys(config)) ||
        throw(
            ArgumentError(
                "gyrokinetic free energy requires temperatures, parallel_edges and moment_edges",
            ),
        )
    temperatures = _sg_free_sequence(config.temperatures, "temperatures")
    drifts = _sg_free_sequence(get(config, :drifts, ntuple(_ -> zero(T), length(owners))), "drifts")
    length(temperatures) == length(drifts) == length(owners) || throw(
        DimensionMismatch(
            "gyrokinetic free energy requires one temperature and drift per population",
        ),
    )
    energy = Tuple(
        _require_finite_positive_real("gyrokinetic reference temperature", v, T) for
        v in temperatures
    )
    drift =
        Tuple(_require_finite_real("gyrokinetic reference parallel drift", v, T) for v in drifts)
    parallel_edges = Tuple(
        _require_finite_real("gyrokinetic normalized parallel cut", x, Float64) for
        x in _sg_free_sequence(config.parallel_edges, "parallel cuts")
    )
    moment_edges = Tuple(
        _require_finite_positive_real("gyrokinetic normalized moment cut", x, Float64) for
        x in _sg_free_sequence(config.moment_edges, "moment cuts")
    )
    for edges in (parallel_edges, moment_edges)
        all(i -> edges[i] < edges[i+1], 1:(length(edges)-1)) || throw(
            ArgumentError("gyrokinetic free energy reference cuts must be strictly increasing"),
        )
    end
    parallel_probability, moment_probability = _sg_free_probabilities(parallel_edges, moment_edges)
    parallel_cuts = _SlabFreeQ[_sg_free_signed_square(_exact_rational(x)) for x in parallel_edges]
    moment_cuts = _SlabFreeQ[_exact_rational(x) for x in moment_edges]
    return _SlabFreeEnergy(
        energy,
        drift,
        parallel_edges,
        moment_edges,
        parallel_cuts,
        moment_cuts,
        parallel_probability,
        moment_probability,
        Dict{NTuple{5,Int},_SlabFreeQ}(),
        Ref{Union{Nothing,_SlabFreeHistory{T}}}(nothing),
    )
end

_sg_free_signed_square(x) = x * abs(x)

function _sg_free_configuration(free)
    return (;
        policy = :gyrocentre_cell_maxwellian_relative_entropy_v1,
        free.temperatures,
        free.drifts,
        free.parallel_edges,
        free.moment_edges,
        parallel_probability = deepcopy(Tuple(free.parallel_probability)),
        moment_probability = deepcopy(Tuple(free.moment_probability)),
    )
end

# a*log(a/b)-a+b by a cancellation-free near-equilibrium expansion. The
# exact population masses multiply the rounded dimensionless logarithm.
function _sg_free_relative_mass(a, b)
    a == b && return zero(_SlabFreeQ)
    Q = _exact_rational
    t = (a - b) / b
    if abs(t) <= 1 // 8
        y = -_from_exact(Float64, t)
        term = 0.0
        for k = 23:-1:0
            term = inv(Float64((k + 1) * (k + 2))) + y * term
        end
        return b * t^2 * Q(term)
    end
    ratio = a / b
    power = ndigits(numerator(ratio); base = 2) - ndigits(denominator(ratio); base = 2)
    mantissa = _from_exact(Float64, _exact_binary_scale(ratio, -power))
    result = a * Q(log(mantissa) + power * log(2.0)) + b - a
    result >= 0 ||
        throw(ArgumentError("gyrokinetic relative entropy lost its positive mass contribution"))
    return result
end

function _sg_free_phase(st, rows, velocity, moments, electrostatic, magnetic)
    em = st.electromagnetic
    free = em.free
    histogram, Q = free.histogram, _exact_rational
    guide = Q(st.B0)
    lengths = map(Q, st.g.L)
    spatial_cells = length(st.phi)
    relative = zeros(_SlabFreeQ, length(rows))
    Kpar = Kmu = particle_free = zero(_SlabFreeQ)
    for k in eachindex(rows)
        empty!(histogram)
        row = rows[k]
        temperature, drift = Q(free.temperatures[k]), Q(free.drifts[k])
        mass = Q(st._qm[k][2])
        number = zero(_SlabFreeQ)
        for i in eachindex(velocity[k])
            weight = Q(st._weight[k][i])
            iszero(weight) && continue
            v, mu = Q(velocity[k][i]), Q(moments[k][i])
            Kpar += weight * mass * v^2 / 2
            Kmu += weight * mu * guide
            parallel = searchsortedlast(
                free.parallel_cuts,
                _sg_free_signed_square(v - drift) * mass / temperature,
            )
            perpendicular = searchsortedlast(free.moment_cuts, mu * guide / temperature)
            cell = ntuple(Val(3)) do d
                floor(Int, mod(Q(row.X[d][i]), lengths[d]) / em.dx[d]) + 1
            end
            key = (cell..., parallel + 1, perpendicular + 1)
            histogram[key] = get(histogram, key, zero(_SlabFreeQ)) + weight
            number += weight
        end
        missing_reference = number
        for (key, weight) in histogram
            reference =
                (number / spatial_cells) *
                free.parallel_probability[key[4]] *
                free.moment_probability[key[5]]
            relative[k] += _sg_free_relative_mass(weight, reference)
            missing_reference -= reference
        end
        relative[k] += missing_reference
        particle_free += temperature * relative[k]
    end
    empty!(histogram)
    return _SlabFreePhase((Kpar, Kmu, electrostatic..., magnetic, Tuple(relative), particle_free))
end

_sg_free_fields(phase::_SlabFreePhase) = phase.polarization + phase.electric + phase.magnetic
_sg_free_total(phase::_SlabFreePhase) = phase.particle_free_energy + _sg_free_fields(phase)
_sg_free_hamiltonian(phase::_SlabFreePhase) =
    phase.parallel + phase.perpendicular + _sg_free_fields(phase)

function _sg_free_opening(st)
    em = st.electromagnetic
    return _SlabFreeOpening(
        map(p -> map(copy, p.X), st.owners),
        map(copy, em.canonical),
        map(copy, st._mu),
        copy(st.phi),
        copy(em.apar),
    )
end

function _sg_free_initial(st, stage, receipt, energy)
    em = st.electromagnetic
    phase = _sg_free_phase(
        st,
        stage,
        em.mechanical,
        st._mu,
        _sg_field_energy(st, one(st.B0)),
        receipt.magnetic_energy,
    )
    _sg_free_hamiltonian(phase) == energy.initial ||
        throw(ArgumentError("gyrokinetic initialized free-energy and Hamiltonian phases differ"))
    budget = (before = phase, after_opening = phase, before_closing = phase, after = phase)
    return _SlabFreeHistory{eltype(st.phi)}(phase, budget, nothing)
end

function _sg_free_parallel_phase!(st, stage, moments)
    em = st.electromagnetic
    _sg_em_solve!(em, st, map(p -> p.vpar, stage); skin = true)
    ampere = _sg_em_receipt!(st, stage)
    electrostatic = _sg_field_energy(st, one(st.B0))
    phase = _sg_free_phase(st, stage, em.mechanical, moments, electrostatic, ampere.magnetic_energy)
    return (; phase, ampere)
end

function _sg_free_check_parallel(budget, receipt)
    before, opened, closing, after = budget
    before == opened ||
        throw(ArgumentError("gyrokinetic parallel pair history contains an opening exchange"))
    (closing.perpendicular, closing.polarization, closing.electric) ==
    (after.perpendicular, after.polarization, after.electric) || throw(
        ArgumentError(
            "gyrokinetic parallel exchange changed fixed moments or electrostatic energy",
        ),
    )
    kinetic, magnetic =
        if receipt isa Union{_SlabCoupledRingParallelPairReport,_SlabCoupledRingChannelReport}
            work = _sg_ring_work_report(receipt)
            work.kinetic_energy_change, work.field_energy_change
        else
            receipt.kinetic_rounding, receipt.field_energy_change
        end
    kinetic == after.parallel - closing.parallel && magnetic == after.magnetic - closing.magnetic ||
        throw(
            ArgumentError(
                "gyrokinetic parallel and magnetic energy changes differ from the pair receipt",
            ),
        )
    return nothing
end

function _sg_free_check_collisions(budget, receipt, half_work; parallel = false)
    before, opened, closing, after = budget
    if receipt === nothing
        before == opened && closing == after ||
            throw(ArgumentError("gyrokinetic source-free energy budget contains collision work"))
        return nothing
    end
    parallel && return _sg_free_check_parallel(budget, receipt)
    receipt isa Union{_SlabCoupledRingParallelPairReport,_SlabCoupledRingChannelReport} &&
        throw(ArgumentError("ring collisions require the parallel energy budget"))
    for (a, b) in ((before, opened), (closing, after))
        (a.parallel, a.polarization, a.electric, a.magnetic) ==
        (b.parallel, b.polarization, b.electric, b.magnetic) || throw(
            ArgumentError("gyrokinetic zero-Larmor collision changed parallel or field energy"),
        )
    end
    work =
        (opened.perpendicular - before.perpendicular, after.perpendicular - closing.perpendicular)
    (half_work === nothing ? all(iszero, work) : work == half_work) &&
        sum(work) == receipt.kinetic_rounding &&
        iszero(receipt.field_energy_change) || throw(
        ArgumentError("gyrokinetic two half-step collision work differs from its source receipt"),
    )
    return nothing
end

function _sg_free_diagnostics(free; parallel = false)
    history = free.history[]
    before, opened, closing, after = history.latest
    function delta(a, b)
        changes = (
            kinetic_and_field_energy = _sg_free_hamiltonian(b) - _sg_free_hamiltonian(a),
            free_energy = _sg_free_total(b) - _sg_free_total(a),
            relative_entropy = map(-, b.relative_entropy, a.relative_entropy),
        )
        parallel || return changes
        return merge(
            changes,
            (
                parallel_kinetic = b.parallel - a.parallel,
                perpendicular_kinetic = b.perpendicular - a.perpendicular,
                polarization = b.polarization - a.polarization,
                electric = b.electric - a.electric,
                magnetic = b.magnetic - a.magnetic,
            ),
        )
    end
    return deepcopy((
        reference = _sg_free_configuration(free),
        relative_entropy = after.relative_entropy,
        particle_free_energy = after.particle_free_energy,
        field_energy = _sg_free_fields(after),
        total = _sg_free_total(after),
        cumulative_change = _sg_free_total(after) - _sg_free_total(history.initial),
        opening_collision = delta(before, opened),
        mover = delta(opened, closing),
        closing_collision = delta(closing, after),
    ))
end

function _sg_free_complete(
    st,
    opening::_SlabFreeOpening{T},
    before,
    opened,
    preclose,
    endpoint,
    moments,
    ampere,
    energy,
    collision,
    half_work;
    parallel_before = nothing,
) where {T}
    em = st.electromagnetic
    electrostatic = _sg_field_energy(st, one(st.B0))
    after =
        _sg_free_phase(st, endpoint, em.mechanical, moments, electrostatic, ampere.magnetic_energy)
    closing = if parallel_before !== nothing
        parallel_before
    elseif preclose === nothing
        after
    else
        _sg_free_phase(st, endpoint, em.mechanical, preclose, electrostatic, ampere.magnetic_energy)
    end
    budget = (before = before, after_opening = opened, before_closing = closing, after = after)
    _sg_free_check_collisions(budget, collision, half_work; parallel = parallel_before !== nothing)
    _sg_free_hamiltonian(before) == energy.before && _sg_free_hamiltonian(after) == energy.after ||
        throw(
            ArgumentError(
                "gyrokinetic free energy and Hamiltonian budgets use different endpoint phases",
            ),
        )
    return _SlabFreeHistory{T}(em.free.history[].initial, budget, opening)
end
