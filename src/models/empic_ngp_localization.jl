# Dense position localization uses the same full-time planar Lorentz row as
# the coupled step. Geometry, roots, and event order are exact stored-input Q.
const _EMPIC1DNGPQ = Rational{BigInt}
const _EMPIC1DNGPDense{T} = @NamedTuple{x::T, vx::T, acceleration::_EMPIC1DNGPQ}
const _EMPIC1DNGPPosition{T} = @NamedTuple{
    ideal::_EMPIC1DNGPQ,
    wrapped::T,
    lifted::_EMPIC1DNGPQ,
    winding::BigInt,
    defect::_EMPIC1DNGPQ,
    pin::_EMPIC1DNGPQ,
}

struct _EMPIC1DNGPRoot{T<:Union{Float32,Float64}}
    population::Int
    particle::Int
    direction::Int
    cut::_EMPIC1DNGPQ
    coefficients::NTuple{3,_EMPIC1DNGPQ}
    bracket::Tuple{T,T}
    exact::Union{Nothing,_EMPIC1DNGPQ}
    grazing::Bool

    function _EMPIC1DNGPRoot(
        population::Int,
        particle::Int,
        direction::Int,
        cut::_EMPIC1DNGPQ,
        coefficients::NTuple{3,_EMPIC1DNGPQ},
        bracket::Tuple{T,T},
        exact::Union{Nothing,_EMPIC1DNGPQ},
        grazing::Bool,
    ) where {T<:Union{Float32,Float64}}
        return new{T}(population, particle, direction, cut, coefficients, bracket, exact, grazing)
    end
end

struct _EMPIC1DNGPLocalization{T<:Union{Float32,Float64},P<:NamedTuple}
    duration::T
    crossings::Vector{_EMPIC1DNGPTransition}
    phase::P
    group_size::Int

    function _EMPIC1DNGPLocalization(
        duration::T,
        crossings::Vector{_EMPIC1DNGPTransition},
        phase::P,
    ) where {T<:Union{Float32,Float64},P<:NamedTuple}
        return new{T,P}(duration, crossings, phase, length(crossings))
    end
end

struct _EMPIC1DNGPLocalizationBudget
    evaluations::Base.RefValue{Int}
    roots::Base.RefValue{Int}
    max_evaluations::Int
    max_crossings::Int

    function _EMPIC1DNGPLocalizationBudget(max_evaluations::Int, max_crossings::Int)
        max_evaluations > 0 && max_crossings > 0 ||
            throw(ArgumentError("planar NGP localization budgets must be positive"))
        return new(Ref(0), Ref(0), max_evaluations, max_crossings)
    end
end

struct _EMPIC1DNGPTravelReject <: Exception
    duration::_EMPIC1DNGPQ
    population::Int
    particle::Int

    function _EMPIC1DNGPTravelReject(duration::_EMPIC1DNGPQ, population::Int, particle::Int)
        return new(duration, population, particle)
    end
end

Base.showerror(io::IO, e::_EMPIC1DNGPTravelReject) = print(
    io,
    "planar NGP smooth travel is not uniquely lifted for population ",
    e.population,
    " row ",
    e.particle,
)

function _empic1d_ngp_lifted_cell(x, node, spacing, n)
    left = floor(Int, x / spacing)
    center = node == left + 1 ? left : left + 1
    mod(center, n) + 1 == node ||
        throw(ArgumentError("planar NGP lifted cell differs from its incoming owner"))
    midpoint, half = center * spacing, spacing / 2
    return midpoint - half, midpoint + half
end

function _empic1d_ngp_evaluate(coefficients, t, evaluations::Ref{Int}, budget::Int)
    evaluations[] < budget ||
        throw(ArgumentError("planar NGP localization evaluation budget exhausted"))
    evaluations[] += 1
    a, b, c = coefficients
    return (a * t + b) * t + c
end

function _empic1d_ngp_exact_sqrt(value::_EMPIC1DNGPQ)
    n, d = numerator(value), denominator(value)
    r, s = isqrt(n), isqrt(d)
    return r^2 == n && s^2 == d ? r // s : nothing
end

_empic1d_ngp_time_bits(h::Float32) = reinterpret(UInt32, h)
_empic1d_ngp_time_bits(h::Float64) = reinterpret(UInt64, h)

function _empic1d_ngp_bracket(::Type{T}, root::_EMPIC1DNGPQ) where {T}
    h = _from_exact(T, root)
    represented = _exact_rational(h)
    represented == root && return h, h
    return represented < root ? (h, nextfloat(h)) : (prevfloat(h), h)
end

function _empic1d_ngp_irrational_bracket(h::T, stop, coefficients, evaluations, budget) where {T}
    upper = _empic1d_ngp_time_bits(h)
    lower = zero(upper)
    # Positive IEEE numbers are monotonically ordered by their unsigned bits.
    # The predicate stays true after the outward monotone segment ends.
    while upper - lower > 1
        mid = lower + ((upper - lower) >> 1)
        t = _exact_rational(reinterpret(T, mid))
        after = t >= stop || _empic1d_ngp_evaluate(coefficients, t, evaluations, budget) > 0
        if after
            upper = mid
        else
            lower = mid
        end
    end
    return reinterpret(T, lower), reinterpret(T, upper)
end

function _empic1d_ngp_root(
    h::T,
    H,
    cut,
    direction,
    x,
    v,
    acceleration,
    s,
    p,
    evaluations,
    budget,
) where {T}
    a, b, c = direction * acceleration / 2, direction * v, direction * (x - cut)
    c <= 0 || throw(ArgumentError("planar NGP origin lies outside its incoming cell"))
    coefficients = (a, b, c)
    if iszero(c) && (b > 0 || (iszero(b) && a > 0))
        return _EMPIC1DNGPRoot(
            s,
            p,
            direction,
            cut,
            coefficients,
            (zero(T), zero(T)),
            zero(H),
            iszero(b),
        )
    end
    (iszero(H) || (a <= 0 && b <= 0)) && return nothing
    stop = a < 0 ? min(H, -b / (2a)) : H
    ending = _empic1d_ngp_evaluate(coefficients, stop, evaluations, budget)
    ending < 0 && return nothing
    if iszero(ending)
        return _EMPIC1DNGPRoot(
            s,
            p,
            direction,
            cut,
            coefficients,
            _empic1d_ngp_bracket(T, stop),
            stop,
            iszero(2a * stop + b),
        )
    end
    exact = if iszero(a)
        -c / b
    else
        discriminant = b^2 - 4a * c
        radical = _empic1d_ngp_exact_sqrt(discriminant)
        radical === nothing ? nothing : (radical - b) / (2a)
    end
    bracket =
        exact === nothing ?
        _empic1d_ngp_irrational_bracket(h, stop, coefficients, evaluations, budget) :
        _empic1d_ngp_bracket(T, exact)
    return _EMPIC1DNGPRoot(s, p, direction, cut, coefficients, bracket, exact, false)
end

function _empic1d_ngp_same_time(a::_EMPIC1DNGPRoot, b::_EMPIC1DNGPRoot)
    a.bracket == b.bracket || return false
    if a.exact !== nothing || b.exact !== nothing
        return a.exact !== nothing && b.exact !== nothing && a.exact == b.exact
    end
    # Rational quadratics sharing an irrational root are proportional. A
    # positive multiple preserves the selected outward root.
    pa, qa = a.coefficients, b.coefficients
    return pa[1] * qa[1] > 0 && pa[1] * qa[2] == qa[1] * pa[2] && pa[1] * qa[3] == qa[1] * pa[3]
end

function _empic1d_ngp_first_roots!(roots::Vector{_EMPIC1DNGPRoot{T}}) where {T}
    isempty(roots) && return roots
    sort!(roots; by = root -> (root.bracket..., root.population, root.particle))
    first_root = first(roots)
    count = 1
    for i = 2:length(roots)
        root = roots[i]
        if !_empic1d_ngp_same_time(first_root, root)
            first_root.bracket[2] <= root.bracket[1] && break
            throw(ArgumentError("distinct planar NGP events overlap at grid time precision"))
        end
        count += 1
    end
    resize!(roots, count)
    for root in roots
        root.grazing && throw(ArgumentError("planar NGP localization reached a grazing event"))
        a, b, _ = root.coefficients
        time = _exact_rational(first(root.bracket))
        b >= 0 && 2a * time + b > 0 ||
            throw(ArgumentError("planar NGP crossing reverses or lacks an outgoing velocity"))
    end
    return roots
end

function _empic1d_ngp_localized_positions(
    dense::Vector{Vector{_EMPIC1DNGPDense{T}}},
    nodes,
    roots::Vector{_EMPIC1DNGPRoot{T}},
    duration::T,
    spacing,
    n,
    period::T,
    pin_bound,
) where {T}
    pending = Dict{Tuple{Int,Int},_EMPIC1DNGPRoot{T}}(
        (root.population, root.particle) => root for root in roots
    )
    H, L = _exact_rational(duration), _exact_rational(period)
    travel_bound = L / 4
    return map(eachindex(dense)) do s
        euler = _EMPIC1DNGPPosition{T}[]
        heun = _EMPIC1DNGPPosition{T}[]
        for (p, row) in enumerate(dense[s])
            x, v = _exact_rational(row.x), _exact_rational(row.vx)
            low = x + H * v
            high = low + H^2 * row.acceleration / 2
            root = get(pending, (s, p), nothing)
            requested = root === nothing ? high : root.cut
            pin = requested - high
            abs(pin) <= pin_bound ||
                throw(ArgumentError("planar NGP event pin exceeds its position bound"))
            origin = (wrapped = row.x, lifted = x, winding = BigInt(0), defect = zero(H))
            xE = low == x ? origin : _periodic_represented_lift(low, period)
            xH = requested == x ? origin : _periodic_represented_lift(requested, period)
            max(abs(low - x), abs(high - x), abs(xE.lifted - x), abs(xH.lifted - x)) <
            travel_bound || throw(_EMPIC1DNGPTravelReject(H, s, p))
            incoming = nodes[s][p]
            left, right = _empic1d_ngp_node_sides(xH.wrapped, spacing, period, n)
            (incoming == left || incoming == right) ||
                throw(ArgumentError("planar NGP materialization left its incoming cell"))
            if root !== nothing
                departing = root.direction == 1 ? left : right
                left != right && iszero(xH.defect) && departing == incoming || throw(
                    ArgumentError("planar NGP cut cannot retain its represented incoming side"),
                )
            end
            push!(euler, (; ideal = low, xE..., pin = zero(H)))
            push!(heun, (; ideal = high, xH..., pin))
        end
        return (; euler, heun)
    end
end

function _empic1d_ngp_validate_velocities(ps::ParticleSet{1}, mobile::Bool)
    all(v -> all(isfinite, v), ps.v) &&
        all(iszero, ps.v[3]) &&
        (mobile || all(v -> all(iszero, v), ps.v)) || throw(
        ArgumentError("planar NGP localization needs finite planar velocities and fixed rows"),
    )
    return nothing
end

function _empic1d_ngp_tolerance(name, value, ::Type{T}) where {T}
    stored = _require_finite_nonnegative_real(name, value, T)
    isfinite(value) && _stored_nonnegative(value) && (iszero(value) || !iszero(stored)) ||
        throw(ArgumentError("$name must remain represented"))
    return _exact_rational(stored)
end

"""
    empic1d_ngp_localize(g, species, owners, Ex, Bz, horizon; kwargs...)

Build the first one-sided planar NGP event plan within a represented smooth
horizon. Ex and Bz are collocated **full-time** input fields. Both are sampled
on the incoming owner. The result carries a duration, ordered crossings, exact
time bounds and separate Euler and Heun positions and winding. It leaves
particles, fields and owner arrays untouched.

Supply the last accepted one-sided owners, or `nothing` for the initial upward
tie. The admitted geometry is the same as the explicit NGP jump. Only the
first certified simultaneous group is returned. A failed crossing, ambiguous
ordering, grazing or reversal raises an error before any input is changed.
The caller advances its smooth field and velocity stages to the returned
duration and uses the retained Heun positions. The localized jump overload
then verifies the accepted positions, identities and outgoing velocities
before composing the existing zero-duration current operator.
"""
function empic1d_ngp_localize(
    g::FourierGrid{1,T},
    species::AbstractVector{<:ParticleSet{1,T}},
    owners::Union{Nothing,AbstractVector{<:AbstractVector{Int}}},
    Ex::AbstractVector{T},
    Bz::AbstractVector{T},
    horizon::Real;
    mobile::AbstractVector{Bool} = trues(length(species)),
    h_min::Real = 2floatmin(T),
    position_atol::Real = zero(T),
    position_rtol::Real = 8eps(T),
    clock_atol::Real = zero(T),
    clock_rtol::Real = 8eps(T),
    max_evaluations::Int = 100_000,
    max_crossings::Int = 1024,
) where {T<:Union{Float32,Float64}}
    budget = _EMPIC1DNGPLocalizationBudget(max_evaluations, max_crossings)
    try
        return _empic1d_ngp_localize(
            g,
            species,
            owners,
            Ex,
            Bz,
            horizon,
            budget;
            mobile,
            h_min,
            position_atol,
            position_rtol,
            clock_atol,
            clock_rtol,
        )
    catch failure
        failure isa _EMPIC1DNGPTravelReject || rethrow()
        throw(ArgumentError(sprint(showerror, failure)))
    end
end

function _empic1d_ngp_localize(
    g::FourierGrid{1,T},
    species::AbstractVector{<:ParticleSet{1,T}},
    owners,
    Ex::AbstractVector{T},
    Bz::AbstractVector{T},
    horizon::Real,
    budget::_EMPIC1DNGPLocalizationBudget;
    mobile,
    h_min,
    position_atol,
    position_rtol,
    clock_atol,
    clock_rtol,
    source_gap::Union{Nothing,_EMPIC1DNGPQ} = nothing,
) where {T<:Union{Float32,Float64}}
    _boris_accuracy_mode() || throw(
        ArgumentError("planar NGP localization requires nearest rounding and gradual underflow"),
    )
    Q = _exact_rational
    context = "planar NGP horizon"
    h = _require_resolved_dt(context, _validated_nonnegative_dt(T, horizon; name = context))
    iszero(h) || _require_original_dt(context, h, horizon)
    minimum = _require_resolved_dt(
        "planar NGP h_min",
        _require_finite_positive_real("h_min", h_min, T),
        h_min,
    )
    (iszero(horizon) || !iszero(h)) && (iszero(h) || h >= minimum) ||
        throw(ArgumentError("planar NGP horizon does not survive the accepted time bounds"))
    h = iszero(h) ? zero(T) : h
    H = source_gap === nothing ? Q(h) : source_gap
    Q(h) <= H || throw(ArgumentError("represented NGP horizon exceeds its exact source gap"))
    enclosure = _from_exact(T, H)
    isfinite(enclosure) ||
        throw(ArgumentError("planar NGP localization horizon cannot be enclosed"))
    if Q(enclosure) < H
        enclosure = nextfloat(enclosure)
        isfinite(enclosure) ||
            throw(ArgumentError("planar NGP localization horizon cannot be enclosed"))
    end
    axes(mobile, 1) == Base.OneTo(length(species)) ||
        throw(DimensionMismatch("planar NGP mobility rows differ from the particle inventory"))
    n, period = only(g.n), only(g.L)
    all(a -> axes(a, 1) == Base.OneTo(n), (Ex, Bz)) ||
        throw(DimensionMismatch("planar NGP full-time fields must match the grid"))
    all(isfinite, Ex) && all(isfinite, Bz) ||
        throw(ArgumentError("planar NGP full-time fields must be finite"))
    pin_absolute = _empic1d_ngp_tolerance("planar NGP position atol", position_atol, T)
    pin_relative = _empic1d_ngp_tolerance("planar NGP position rtol", position_rtol, T)
    time_absolute = _empic1d_ngp_tolerance("planar NGP clock atol", clock_atol, T)
    time_relative = _empic1d_ngp_tolerance("planar NGP clock rtol", clock_rtol, T)
    pin_relative < 1 && time_relative < 1 ||
        throw(ArgumentError("planar NGP localization relative tolerances must be below one"))

    inventory = _empic1d_ngp_inventory(species, owners, g, zero(T))
    evaluations_before, roots_before = budget.evaluations[], budget.roots[]
    roots = _EMPIC1DNGPRoot{T}[]
    dense = Vector{Vector{_EMPIC1DNGPDense{T}}}(undef, length(species))
    for (s, ps) in enumerate(species)
        factor = _boris_exact_factor(_validated_boris_factor(ps))
        _empic1d_ngp_validate_velocities(ps, mobile[s])
        dense[s] = _EMPIC1DNGPDense{T}[]
        for p in eachindex(ps.weight)
            x, vx = ps.x[1][p], ps.v[1][p]
            node = inventory.nodes[s][p]
            # Ex and Bz share the same collocated NGP stencil. These are the
            # original full-time fields, without a staggered magnetic prime.
            ax = mobile[s] ? factor * (Q(Ex[node]) + Q(ps.v[2][p]) * Q(Bz[node])) : zero(H)
            push!(dense[s], (; x, vx, acceleration = ax))
            mobile[s] || continue
            X, V = Q(x), Q(vx)
            left, right = _empic1d_ngp_lifted_cell(X, node, inventory.spacing, n)
            for (cut, direction) in ((left, -1), (right, 1))
                root = _empic1d_ngp_root(
                    enclosure,
                    H,
                    cut,
                    direction,
                    X,
                    V,
                    ax,
                    s,
                    p,
                    budget.evaluations,
                    budget.max_evaluations,
                )
                root === nothing && continue
                budget.roots[] < budget.max_crossings ||
                    throw(ArgumentError("planar NGP localization crossing budget exhausted"))
                budget.roots[] += 1
                push!(roots, root)
            end
        end
    end
    _empic1d_ngp_first_roots!(roots)
    bracket = isempty(roots) ? nothing : first(roots).bracket
    duration = h
    if bracket !== nothing
        duration, upper = bracket
        exact_zero = iszero(upper)
        (exact_zero || duration >= minimum) ||
            throw(ArgumentError("planar NGP positive event is below h_min"))
        Q(upper) - Q(duration) <= time_absolute + time_relative * Q(upper) ||
            throw(ArgumentError("planar NGP event bracket exceeds its clock bound"))
    end
    positions = _empic1d_ngp_localized_positions(
        dense,
        inventory.nodes,
        roots,
        duration,
        inventory.spacing,
        n,
        period,
        pin_absolute + pin_relative * Q(period),
    )
    crossings = _EMPIC1DNGPTransition[
        (
            population = root.population,
            particle = root.particle,
            id = species[root.population].id[root.particle],
            direction = root.direction,
        ) for root in roots
    ]
    bindings = map(species) do ps
        return (
            q = ps.q,
            m = ps.m,
            weight = collect(ps.weight),
            id = collect(ps.id),
            tag = collect(ps.tag),
        )
    end
    phase = (;
        geometry = (n = g.n, L = g.L, dx = g.dx),
        horizon = h,
        source_gap = H,
        bracket,
        roots,
        evaluations = budget.evaluations[] - evaluations_before,
        root_candidates = budget.roots[] - roots_before,
        mobile = BitVector(mobile),
        owners_before = inventory.nodes,
        ideal_charge_before = inventory.charge,
        bindings,
        dense,
        positions,
    )
    return _EMPIC1DNGPLocalization(duration, crossings, phase)
end

"""
    empic1d_charge_jump(g, electric_before, species, localization; kwargs...)

Complete a localized planar NGP jump using the accepted smooth-stage particles
and longitudinal field. Every particle must match the retained Heun position,
weight and provenance. The existing crossing operator validates the actual
outgoing velocities and returns the next one-sided owner inventory.
"""
function empic1d_charge_jump(
    g::FourierGrid{1,T},
    electric_before::AbstractVector{T},
    species::AbstractVector{<:ParticleSet{1,T}},
    localization::_EMPIC1DNGPLocalization{T};
    background_charge::Real = zero(T),
    neutralize::Bool = false,
    charge_atol::Real = zero(T),
    field_atol::Real = zero(T),
    rtol::Real = 64eps(T),
) where {T<:Union{Float32,Float64}}
    return _empic1d_ngp_localized_jump(
        g,
        electric_before,
        species,
        localization,
        background_charge,
        neutralize,
        charge_atol,
        field_atol,
        rtol,
        nothing,
    )
end

function _empic1d_ngp_localized_jump(
    g::FourierGrid{1,T},
    electric_before::AbstractVector{T},
    species::AbstractVector{<:ParticleSet{1,T}},
    localization::_EMPIC1DNGPLocalization{T},
    background_charge,
    neutralize,
    charge_atol,
    field_atol,
    rtol,
    meter,
) where {T<:Union{Float32,Float64}}
    phase = localization.phase
    isequal(phase.geometry, (n = g.n, L = g.L, dx = g.dx)) ||
        throw(ArgumentError("localized planar NGP jump grid differs"))
    isempty(localization.crossings) &&
        throw(ArgumentError("localized planar NGP jump requires a crossing"))
    # A subset of a simultaneous group can pass every individual cut and
    # Gauss check while leaving an outgoing marker on its incoming node.
    # Compare the supplied group with the roots kept by the localizer.
    crossings = localization.crossings
    key(row) = (row.population, row.particle)
    ordered = issorted(crossings; by = key) ? crossings : sort(crossings; by = key)
    length(ordered) == length(phase.roots) == localization.group_size &&
        all(zip(ordered, phase.roots)) do (row, root)
            key(row) == key(root) && row.direction == root.direction
        end || throw(ArgumentError("localized planar NGP crossing group differs from its roots"))
    _espic_validate_collection_type(species, g)
    length(species) == length(phase.bindings) ||
        throw(DimensionMismatch("localized planar NGP jump populations differ"))
    for (s, ps) in enumerate(species)
        _check_particle_storage_axes(ps)
        _empic1d_ngp_validate_velocities(ps, phase.mobile[s])
        saved = phase.bindings[s]
        positions = phase.positions[s].heun
        isequal((ps.q, ps.m), (saved.q, saved.m)) &&
            isequal(ps.weight, saved.weight) &&
            isequal(ps.id, saved.id) &&
            isequal(ps.tag, saved.tag) &&
            length(positions) == nparticles(ps) &&
            all(p -> isequal(ps.x[1][p], positions[p].wrapped), eachindex(positions)) || throw(
            ArgumentError("localized planar NGP jump particles differ from the accepted endpoint"),
        )
    end
    return _empic1d_ngp_charge_jump(
        g,
        electric_before,
        species,
        phase.owners_before,
        localization.crossings,
        phase.mobile,
        background_charge,
        neutralize,
        charge_atol,
        field_atol,
        rtol,
        meter,
    )
end
