const _CIEPieces = CUDA.CuArray{NTuple{4,Float64},1,CUDA.DeviceMemory}
const _CIEBinding = Tuple{_CHF,_CHF,_CHF,_CHF,_CHF,_CHI,_CHT}
const _CIEOrbit = Tuple{_CHF,_CHF}
const _CIEReport = NamedTuple{
    (:iterations, :velocity_residual, :ampere_residual, :gauss, :continuity, :work),
    Tuple{Int,Float64,Float64,Float64,Float64,NTuple{5,Rational{BigInt}}},
}

mutable struct _CIEPopulationWork
    orbit::_CIEOrbit
    const v_prediction::_CHF
    const residual::_CHF
    const pieces::_CIEPieces
    const work::NTuple{3,_CHF}
    const keys::_CHI
    const offsets::_CHStatus
end

mutable struct _ResidentCUDAImplicitElectrostatic{C} <: _CH.CUDAImplicitElectrostaticStepper
    const configuration::C
    const species::Vector{_CHParticle}
    const owners::Tuple{Vararg{_CHParticle}}
    counts::Vector{Int}
    binding::Vector{_CIEBinding}
    motion::Vector{_CIEPopulationWork}
    opening_particles::Vector{_CIEOrbit}
    pending_opening::Vector{_CIEOrbit}
    fields::_CUDAESFields
    candidate::_CUDAESFields
    opening_fields::_CUDAESFields
    impulse::_CHF
    candidate_impulse::_CHF
    const midpoint::_CHF
    const prediction::_CHF
    const residual::_CHF
    const gauss::_CHF
    const continuity::_CHF
    const field_work::NTuple{2,_CHF}
    const status::_CHStatus
    const context::CUDA.CuContext
    const device::CUDA.CuDevice
    const stream::CUDA.CuStream
    const busy::Threads.Atomic{Bool}
    initialized::Bool
    time::Float64
    step::Int
    last::Union{Nothing,_CIEReport}
end

_cie_orbit(count) = (_ch_float(count), _ch_float(count))

function _cie_allocate(configuration, owners, ctx, dev, stream)
    n = configuration.n
    counts = Int[length(ps.weight) for ps in owners]
    return _ch_scope(ctx, stream) do
        work = map(counts) do count
            _CIEPopulationWork(
                _cie_orbit(count),
                _ch_float(count),
                _ch_float(count),
                _CIEPieces(undef, count),
                _ch_vector3(count),
                _CHI(undef, count),
                _CHStatus(undef, n + 1),
            )
        end
        _ResidentCUDAImplicitElectrostatic(
            configuration,
            owners,
            Tuple(owners),
            counts,
            _ch_binding.(owners),
            work,
            _cie_orbit.(counts),
            _cie_orbit.(counts),
            _ces_fields(n),
            _ces_fields(n),
            _ces_fields(n),
            _ch_float(n),
            _ch_float(n),
            _ch_float(n),
            _ch_float(n),
            _ch_float(n),
            _ch_float(n),
            _ch_float(n),
            (_ch_float(n), _ch_float(n)),
            _CHStatus(undef, 3),
            ctx,
            dev,
            stream,
            Threads.Atomic{Bool}(false),
            false,
            0.0,
            0,
            nothing,
        )
    end
end

function _CH.cuda_implicit_electrostatic_stepper(
    n::Integer,
    L::Float64,
    species::AbstractVector;
    dt::Real,
    background_charge::Real = 0.0,
    mean_electric::Real = 0.0,
    atol::Real = 1e-13,
    rtol::Real = 1e-11,
    max_iterations::Integer = 48,
)
    Sys.WORD_SIZE == 64 && 5 <= n <= _CH_INDEX_LIMIT ||
        throw(ArgumentError("CUDA implicit electrostatic grid exceeds its native index range"))
    _CH._boris_accuracy_mode() || throw(
        ArgumentError(
            "CUDA implicit electrostatic requires host nearest rounding and gradual underflow",
        ),
    )
    _ch_positive("periodic length", L)
    dx = _ch_positive("cell length", L / n)
    h = _ch_positive("fixed timestep", _ch_duration(dt))
    absolute = _ch_positive("absolute solver tolerance", Float64(atol))
    relative = _ch_positive("relative solver tolerance", Float64(rtol))
    absolute < 1 && relative < 1 && 1 <= max_iterations <= typemax(Int) || throw(
        ArgumentError(
            "CUDA implicit electrostatic requires tolerances below one and a positive Int iteration limit",
        ),
    )
    Q = _CH._exact_rational
    Q(L) == n * Q(dx) || throw(
        ArgumentError(
            "CUDA implicit electrostatic requires an exactly represented periodic grid tiling",
        ),
    )
    CUDA.functional() ||
        throw(ArgumentError("CUDA implicit electrostatic requires a functional CUDA device"))
    owners = _ch_populations(species)
    original = Tuple((ps.q, ps.m) for ps in owners)
    kicks = map(original) do (q, m)
        _ch_supported(q) && _ch_supported(m) && m > 0 || throw(
            ArgumentError(
                "CUDA implicit electrostatic requires normal mass and normal or zero signed charge",
            ),
        )
        value = _CH._from_exact(Float64, Q(h) * Q(q) / Q(m))
        _ch_supported(value) && (_ch_zero(q) || !_ch_zero(value)) || throw(
            ArgumentError("CUDA implicit electrostatic full kick exceeds its native range"),
        )
        value
    end
    configuration = (;
        n = Int(n),
        L,
        dx,
        dt = h,
        background = _ces_signed(background_charge, "background charge"),
        mean_electric = _ces_signed(mean_electric, "initial mean electric field"),
        species = original,
        kicks,
        atol = absolute,
        rtol = relative,
        max_iterations = Int(max_iterations),
        orbit = :tsc_nodal_and_linear_face_orbit_midpoint,
        deposition = :ordered_opening_chart_and_population_row,
        field = :longitudinal_ampere_including_mean,
    )
    ctx, dev = CUDA.context(owners[1].x[1]), CUDA.device(owners[1].x[1])
    for ps in owners
        count = length(ps.weight)
        count <= _CH_INDEX_LIMIT ||
            throw(ArgumentError("CUDA implicit electrostatic population exceeds its index domain"))
        foreach(a -> _ch_leaf(a, count, ctx, dev), _ch_particle_leaves(ps))
    end
    _ch_independent(Any[a for ps in owners for a in _ch_particle_leaves(ps)])
    CUDA.context()
    CUDA.stream()
    stream = CUDA.context!(ctx) do
        CUDA.CuStream()
    end
    return _cie_allocate(configuration, owners, ctx, dev, stream)
end

function _cie_bound(st, species)
    _CH._boris_accuracy_mode() || throw(
        ArgumentError(
            "CUDA implicit electrostatic requires host nearest rounding and gradual underflow",
        ),
    )
    k = length(st.owners)
    axes(species, 1) == Base.OneTo(k) &&
        length(st.species) == length(st.counts) == length(st.binding) == k &&
        length(st.motion) == length(st.opening_particles) == length(st.pending_opening) == k ||
        throw(ArgumentError("CUDA implicit electrostatic requires its bound population order"))
    n = st.configuration.n
    arrays = Any[
        _ces_arrays(st.fields)...,
        _ces_arrays(st.candidate)...,
        _ces_arrays(st.opening_fields)...,
        st.impulse,
        st.candidate_impulse,
        st.midpoint,
        st.prediction,
        st.residual,
        st.gauss,
        st.continuity,
        st.field_work...,
    ]
    foreach(a -> _ch_leaf(a, n, st.context, st.device), arrays)
    _ch_leaf(st.status, 3, st.context, st.device)
    push!(arrays, st.status)
    for (s, ps) in enumerate(species)
        ps === st.species[s] === st.owners[s] &&
            isequal((ps.q, ps.m), st.configuration.species[s]) || throw(
            ArgumentError("CUDA implicit electrostatic population or original factors changed"),
        )
        count, w = st.counts[s], st.motion[s]
        leaves = _ch_binding(ps)
        0 <= count <= _CH_INDEX_LIMIT &&
            all(i -> leaves[i] === st.binding[s][i], eachindex(leaves)) ||
            throw(ArgumentError("CUDA implicit electrostatic bound particle storage changed"))
        rows = (
            leaves...,
            st.opening_particles[s]...,
            st.pending_opening[s]...,
            w.orbit...,
            w.v_prediction,
            w.residual,
            w.work...,
            w.keys,
        )
        foreach(a -> _ch_leaf(a, count, st.context, st.device), rows)
        _ch_vector_binding(w.pieces, count, st.context, st.device)
        _ch_leaf(w.offsets, n + 1, st.context, st.device)
        append!(arrays, rows)
        push!(arrays, w.pieces, w.offsets)
    end
    _ch_independent(arrays)
    return nothing
end

function _cie_validate_particles(st, species)
    for ps in species
        _ch_launch!(
            st,
            "implicit electrostatic particle values",
            _ch_particle_values!,
            length(ps.weight),
            ps.x[1],
            ps.v,
            ps.weight,
            st.configuration.L,
        )
    end
    return nothing
end

function _cie_sort!(st, openings)
    (; n, L, dx) = st.configuration
    for (w, (x, _)) in zip(st.motion, openings)
        _ch_launch!(
            st,
            "implicit electrostatic opening charts",
            _cie_keys!,
            length(x),
            w.keys,
            x,
            L,
            dx,
            n,
        )
        isempty(w.keys) || sort!(w.keys)
        _ch_launch!(
            st,
            "implicit electrostatic chart offsets",
            _cie_offsets!,
            n + 1,
            w.offsets,
            w.keys,
        )
    end
    return nothing
end

function _cie_accumulator(st, s)
    (; atol, rtol) = st.configuration
    return (;
        first = s == 1,
        last = s == length(st.species),
        tail = st.gauss,
        lo = st.continuity,
        hi = st.residual,
        atol,
        rtol,
    )
end

function _cie_charge!(st, rho, species, orbits)
    (; n, L, dx, background) = st.configuration
    fill!(rho, background)
    for (s, (ps, w, (x, _))) in enumerate(zip(species, st.motion, orbits))
        _ch_launch!(
            st,
            "implicit electrostatic ordered charge",
            _cie_assemble_charge!,
            n,
            rho,
            x,
            ps.weight,
            ps.q,
            w.keys,
            w.offsets,
            L,
            dx,
            _cie_accumulator(st, s),
        )
    end
    return nothing
end

function _cie_max(array)
    isempty(array) && return 0.0
    value = maximum(abs, array)
    isfinite(value) ||
        throw(ArgumentError("CUDA implicit electrostatic reduction exceeds the native range"))
    return value
end

_cie_tolerance(config, scale) = config.atol + config.rtol * scale

function _cie_residuals!(st, species, openings, closings, E0, E1, I)
    (; n, L, dx, dt, kicks) = st.configuration
    _ch_launch!(st, "implicit electric midpoint", _cie_midfield!, n, st.midpoint, E0, E1)
    fill!(I, 0.0)
    vr, vs = 0.0, 1.0
    for (s, (ps, w, (x0, v0), (x1, v1))) in enumerate(zip(species, st.motion, openings, closings))
        _ch_launch!(
            st,
            "implicit particle midpoint",
            _cie_particles!,
            length(x0),
            x1,
            w.v_prediction,
            w.residual,
            w.pieces,
            w.work,
            x0,
            v0,
            v1,
            ps.weight,
            st.midpoint,
            kicks[s],
            ps.q,
            ps.m,
            dt,
            L,
            dx,
            n,
        )
        _ch_launch!(
            st,
            "implicit electrostatic ordered current",
            _cie_assemble_impulse!,
            n,
            I,
            w.pieces,
            w.keys,
            w.offsets,
            _cie_accumulator(st, s),
        )
        vr = max(vr, _cie_max(w.residual))
        vs = max(vs, _cie_max(v0), _cie_max(v1))
    end
    _ch_launch!(
        st,
        "implicit Ampere row",
        _cie_ampere!,
        n,
        st.prediction,
        st.residual,
        st.field_work...,
        E0,
        E1,
        I,
        st.midpoint,
        dx,
    )
    er = _cie_max(st.residual)
    es = max(1.0, _cie_max(E0), _cie_max(E1), _cie_max(I))
    return (
        velocity = vr / vs,
        ampere = er / es,
        admitted = vr <= _cie_tolerance(st.configuration, vs) &&
                   er <= _cie_tolerance(st.configuration, es),
    )
end

function _cie_constraints(st, opening, closing, impulse)
    (; n, dx, atol, rtol) = st.configuration
    _ch_launch!(
        st,
        "implicit Gauss and charge continuity",
        _cie_constraints!,
        n,
        st.gauss,
        st.continuity,
        opening.rho,
        closing.rho,
        closing.Ex,
        impulse,
        dx,
        atol,
        rtol,
    )
    return _cie_max(st.gauss), _cie_max(st.continuity)
end

function _cie_neutral_mean(st, rho)
    (; n, dx) = st.configuration
    average = sum(rho) / n
    scale = max(1.0, dx * _cie_max(rho))
    isfinite(scale) &&
        isfinite(average) &&
        abs(dx * average) <= _cie_tolerance(st.configuration, scale) || throw(
        ArgumentError(
            "CUDA implicit electrostatic periodic charge exceeds the neutrality tolerance",
        ),
    )
    return average
end

_cie_work(st) = (
    ntuple(k -> sum(w -> _aoh_reduced(w.work[k]), st.motion), 3)...,
    map(_aoh_reduced, st.field_work)...,
)

function _cie_report(st, iteration, residuals, opening, closing, impulse)
    gauss, continuity = _cie_constraints(st, opening, closing, impulse)
    return (;
        iterations = iteration,
        velocity_residual = residuals.velocity,
        ampere_residual = residuals.ampere,
        gauss,
        continuity,
        work = _cie_work(st),
    )
end

function _cie_seed!(st, fields, species, openings)
    _cie_sort!(st, openings)
    _cie_charge!(st, fields.rho, species, openings)
    (; dx, n, mean_electric) = st.configuration
    mean_charge = _cie_neutral_mean(st, fields.rho)
    fields.Ex .= dx .* (fields.rho .- mean_charge)
    accumulate!(+, st.prediction, fields.Ex)
    mean_prefix = sum(st.prediction) / n
    fields.Ex .= (st.prediction .- mean_prefix) .+ mean_electric
    fill!(st.candidate_impulse, 0.0)
    _cie_constraints(st, fields, fields, st.candidate_impulse)
    _ciy_initial_mean_ok(st, (; E = (fields.Ex,)), mean_electric) ||
        throw(ArgumentError("CUDA implicit electrostatic initial mean Ex exceeds tolerance"))
    return nothing
end

_cie_public_orbits(species) = [(ps.x[1], ps.v[1]) for ps in species]

function _CH.init!(st::_ResidentCUDAImplicitElectrostatic, species::AbstractVector = st.species)
    _ces_acquire(st)
    try
        _ces_scope(st) do
            _cie_bound(st, species)
            _cie_validate_particles(st, species)
            _cie_seed!(st, st.candidate, species, _cie_public_orbits(species))
            CUDA.synchronize(st.stream)
        end
        st.fields, st.candidate = st.candidate, st.fields
        st.impulse, st.candidate_impulse = st.candidate_impulse, st.impulse
        st.initialized, st.time, st.step, st.last = true, 0.0, 0, nothing
        return st
    finally
        _ces_release(st)
    end
end

function _cie_boundary_clock(st)
    st.step >= 0 &&
        iszero(st.step) == (st.last === nothing) &&
        isequal(st.time, _CH._fixed_step_replayed_time(st.configuration.dt, st.step)) ||
        throw(ArgumentError("CUDA implicit electrostatic fixed step history differs"))
    return nothing
end

function _cie_solve!(st, species, openings, opening = st.fields)
    closings = [w.orbit for w in st.motion]
    E0, E1 = opening.Ex, st.candidate.Ex
    copyto!(E1, E0)
    for ((_, v0), (_, v1)) in zip(openings, closings)
        copyto!(v1, v0)
    end
    _cie_sort!(st, openings)
    _cie_charge!(st, st.candidate.rho, species, openings)
    _cie_neutral_mean(st, st.candidate.rho)
    fill!(st.candidate_impulse, 0.0)
    opening_charge = _CUDAESFields(st.candidate.rho, E0)
    _cie_constraints(st, opening_charge, opening, st.candidate_impulse)
    for iteration = 1:st.configuration.max_iterations
        residuals = _cie_residuals!(st, species, openings, closings, E0, E1, st.candidate_impulse)
        if residuals.admitted
            _cie_charge!(st, st.candidate.rho, species, closings)
            _cie_neutral_mean(st, st.candidate.rho)
            report =
                _cie_report(st, iteration, residuals, opening, st.candidate, st.candidate_impulse)
            return report
        end
        copyto!(E1, st.prediction)
        for (w, (_, v1)) in zip(st.motion, closings)
            copyto!(v1, w.v_prediction)
        end
    end
    throw(
        ArgumentError("CUDA implicit electrostatic midpoint failed its coupled residual tolerance"),
    )
end

function _CH.step!(
    st::_ResidentCUDAImplicitElectrostatic,
    species::AbstractVector = st.species;
    dt::Real = st.configuration.dt,
)
    _ces_acquire(st)
    try
        h = _ch_duration(dt, st.configuration.dt)
        next = _ces_scope(st) do
            _cie_bound(st, species)
            st.initialized ||
                throw(ArgumentError("initialize CUDA implicit electrostatic before stepping"))
            _cie_boundary_clock(st)
            _cie_validate_particles(st, species)
            _ch_zero(h) && return nothing
            time, step = _CH._validated_step_clock(st.time, st.step, h)
            openings = _cie_public_orbits(species)
            report = _cie_solve!(st, species, openings)
            new_binding = map(species, st.motion, st.binding) do ps, w, b
                (w.orbit..., b[3], b[4], ps.weight, ps.id, ps.tag)
            end
            for (out, origin) in zip(st.pending_opening, openings)
                copyto!.(out, origin)
            end
            CUDA.synchronize(st.stream)
            (time, step, report, new_binding, openings)
        end
        next === nothing && return st
        time, step, report, new_binding, openings = next
        for (ps, leaves, w, old) in zip(st.species, new_binding, st.motion, openings)
            ps.x = (leaves[1],)
            ps.v = (leaves[2], leaves[3], leaves[4])
            w.orbit = old
        end
        st.binding = new_binding
        st.opening_fields, st.fields, st.candidate = st.fields, st.candidate, st.opening_fields
        st.impulse, st.candidate_impulse = st.candidate_impulse, st.impulse
        st.opening_particles, st.pending_opening = st.pending_opening, st.opening_particles
        st.time, st.step, st.last = time, step, report
        return st
    finally
        _ces_release(st)
    end
end
