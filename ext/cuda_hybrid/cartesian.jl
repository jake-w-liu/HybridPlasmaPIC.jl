# Cartesian, collocated periodic Hall hybrid. The D1 specialized model keeps
# its closure-specific workspaces, schemas and exact replay rules.
const _CXReal = Union{Float32,Float64}
const _CXVector{T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}
const _CXParticle{D,T} = _CH.ParticleSet{D,T,_CXVector{T},_CXVector{T},_CXVector{T},_CHI,_CHT}
const _CXModel = Union{
    _CH.HybridModel{_CH.CGLElectrons{Float32}},
    _CH.HybridModel{<:_CH._FluxLimitedTransportClosure},
    _CH.HybridModel{_CH.ConductingElectrons{Float32}},
    _CH.HybridModel{_CH.ConductingElectrons{Float64}},
    _CH.HybridModel{_CH.FieldAlignedConductingElectrons{Float32}},
    _CH.HybridModel{_CH.TransportElectrons{Float32}},
    _CH.HybridModel{_CH.TransportElectrons{Float64}},
    _CH.HybridModel{_CH.EvolvingElectrons{Float32}},
    _CH.HybridModel{_CH.EvolvingElectrons{Float64}},
    _CH.HybridModel{_CH.IsothermalElectrons{Float32}},
    _CH.HybridModel{_CH.PolytropicElectrons{Float32}},
}

mutable struct _CartesianHybrid{D,T,P,G,S,C,F,W,R,H} <: _CH.CUDAHybridStepper
    const g::G
    const shape::S
    const configuration::C
    const dt::T
    const NB::Int
    const species::Vector{P}
    const owners::Tuple{Vararg{P}}
    bindings::Vector{Tuple}
    fields::F
    candidate::F
    motion::Vector{W}
    const work::R
    const fourier::H
    const status::_CHStatus
    const context::CUDA.CuContext
    const device::CUDA.CuDevice
    const stream::CUDA.CuStream
    const busy::Threads.Atomic{Bool}
    rounded_ngp::Bool
    legacy_recoil::Bool
    initialized::Bool
    primed::Bool
    time::T
    step::Int
    last_dt::T
    last_dissipation::Union{Nothing,_CXBound}
    last_policy::Int
end

_cx_array(T, n) = CUDA.CuArray{T,length(n),CUDA.DeviceMemory}(undef, n)
_cx_vectors(T, n) = ntuple(_ -> _cx_array(T, n), 3)
_cx_motion(::Val{D}, T, k, config) where {D} = (
    offsets = _cx_motion_offsets(Val(D), T, k, config),
    x = ntuple(_ -> _cx_array(T, (k,)), Val(D)),
    v = _cx_vectors(T, (k,)),
    xmid = ntuple(_ -> _cx_array(T, (k,)), Val(D)),
    vpred = _cx_vectors(T, (k,)),
    Ep = _cx_vectors(T, (k,)),
    Bp = _cx_vectors(T, (k,)),
    scales = ntuple(_ -> _cx_array(T, (k,)), 4),
)
function _cx_friction(T, n, c)
    _cx_mixture(c) || return nothing
    return (
        total = _cx_array(T, n),
        field = _cx_vectors(T, n),
        parts = map(_ -> _cx_array(T, n), c.charge_ratios),
        slips = map(_ -> _cx_vectors(T, n), c.charge_ratios),
    )
end
_cx_drag_arrays(w) = (w.field..., w.parts..., Iterators.flatten(w.slips)...)
_cx_drag_storage(w) = w === nothing ? () : (w.total, _cx_drag_arrays(w)...)

_cx_fields(T, n, config) = (;
    _cx_accumulator(n, config)...,
    Eforce = _cx_separate_force(config) ? _cx_vectors(T, n) : nothing,
    opening = _cx_opening(T, n, config),
    gyrotropic = _cx_cgl_fields(T, n, config),
    friction = _cx_friction(T, n, config),
    n = _cx_array(T, n),
    ui = _cx_vectors(T, n),
    B = _cx_vectors(T, n),
    E = _cx_vectors(T, n),
    J = _cx_vectors(T, n),
    pe = _cx_array(T, n),
    gradp = ntuple(_ -> _cx_array(T, n), _cx_cgl(config) ? 3 : length(n)),
    ninv = _cx_array(T, n),
)
_cx_binding(ps) = (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
_cx_rate_arrays(r::NTuple{4}) = (r[1]..., r[2]..., r[3]..., r[4]...)
_cx_rate_arrays(r::Tuple{Any}) = only(r)
_cx_grid_work(w) = (
    _cx_pressure_arrays(w.adiabatic)...,
    _cx_cgl_scratch(w.gyrotropic)...,
    _cx_drag_storage(w.friction)...,
    w.raw...,
    w.frozen_n,
    w.frozen_ui...,
    w.pe,
    w.gradp...,
    w.ninv,
    w.trial...,
    w.E...,
    w.J...,
    (w.lap === nothing ? () : w.lap)...,
    _cx_rate_arrays(w.rates)...,
)

# Retain the native reduction for ordinary spacing. In three dimensions
# the first area can overflow, vanish or round in the subnormal range
# even though the full cell has a normal volume. Only construction
# needs this host calculation.
_cx_cell_volume(dx) = prod(dx)
function _cx_cell_volume(dx::NTuple{3,T}) where {T<:_CXReal}
    area = dx[1] * dx[2]
    floatmin(T) <= area <= floatmax(T) && return prod(dx)
    return _CH._from_exact(T, prod(_CH._exact_rational, dx))
end

function _cx_normal(x, name)
    _ch_supported(x) && x > 0 || throw(ArgumentError("CUDA hybrid $name must be positive normal"))
    return x
end

function _cx_closure(T, closure::_CH.IsothermalElectrons{<:_CXReal})
    Te = T(closure.Te)
    iszero(closure.Te) || _cx_normal(Te, "temperature")
    return (; Te)
end

function _cx_closure(T, closure::_CH.PolytropicElectrons{<:_CXReal})
    closure.γ == 2 || throw(ArgumentError("Cartesian CUDA hybrid requires represented gamma = 2"))
    pe0 = T(closure.pe0)
    iszero(closure.pe0) || _cx_normal(pe0, "reference pressure")
    n0 = _cx_normal(T(closure.n0), "reference density")
    return (pressure = (; policy = _CH_QUADRATIC_PRESSURE_POLICY, pe0, n0, gamma = T(2)),)
end

function _cx_closure(T, closure::_CH.TransportElectrons{<:_CXReal})
    gamma = _cx_normal(T(closure.γ), "transport adiabatic index")
    gamma > one(T) || throw(ArgumentError("CUDA adiabatic index must exceed one at grid precision"))
    return (adiabatic = (; gamma, policy = :ohmic_electron_rk4),)
end

function _cx_closure(T, closure::_CH.EvolvingElectrons{<:_CXReal})
    gamma = _cx_normal(T(closure.γ), "adiabatic index")
    gamma > one(T) || throw(ArgumentError("CUDA adiabatic index must exceed one at grid precision"))
    return (adiabatic = (; gamma, policy = :ideal_electron_rk4),)
end

function _cx_closure(T, closure::Union{_CH.ConductingElectrons,_CH.FieldAlignedConductingElectrons})
    gamma = _cx_normal(T(closure.γ), "adiabatic index")
    gamma > one(T) || throw(ArgumentError("CUDA adiabatic index must exceed one at grid precision"))
    policy, parallel, perpendicular = if closure isa _CH.ConductingElectrons
        k = _CH._electron_conductivity(closure, T)
        (:isotropic_spectral, k, k)
    else
        (:field_aligned_spectral, _CH._field_aligned_conductivities(closure, T)...)
    end
    _ch_supported(parallel) && _ch_supported(perpendicular) ||
        throw(ArgumentError("CUDA conductivity requires normal coefficients or zero"))
    return (adiabatic = (; gamma, policy, parallel, perpendicular),)
end

_cx_closure(T, closure) = throw(
    ArgumentError(
        "Cartesian CUDA hybrid requires isothermal, quadratic, CGL or evolving electrons",
    ),
)

# The exponent stored in the grid precision defines both the pressure
# and its internal energy. Preserve the original quadratic layouts when
# no arithmetic policy was supplied.
function _cx_scaled_pressure(T, closure)
    pe0, n0, gamma = T(closure.pe0), T(closure.n0), T(closure.γ)
    iszero(closure.pe0) || _cx_normal(pe0, "reference pressure")
    _cx_normal(n0, "reference density")
    1 < closure.γ <= 3 && 1 < gamma <= 3 ||
        throw(ArgumentError("scaled CUDA pressure requires 1 < gamma <= 3 at both precisions"))
    return (pressure = (; policy = :scaled_power_v1, pe0, n0, gamma),)
end

function _cx_law(c)
    haskey(c, :Te) && return c.Te
    p = c.pressure
    p.policy === :scaled_power_v1 && return _cx_power_law(p)
    return _ch_quadratic_law(Float64(p.pe0), Float64(p.n0))
end

# The optional Float32 chart stores the unresolved displacement and
# uses it in the particle shape at the opening, midpoint and endpoint.
_cx_compensated(c) = haskey(c, :particle_coordinates)
_cx_transport(c) = haskey(c, :adiabatic) && c.adiabatic.policy === :ohmic_electron_rk4
function _cx_schema(c)
    _cx_transport(c) && return 39 + _cx_diffusive(c) + 2 * _cx_compensated(c)
    return _cx_closure_schema(c) + 19 * _cx_compensated(c)
end

function _cx_closure_schema(c)
    _cx_cgl(c) && return 14
    if _cx_live(c)
        _cx_conducting(c) || return 7
        law = c.adiabatic
        if _cx_limited(law)
            return 10 + 2 * (law.policy === :field_aligned_harmonic_spectral) + law.spitzer
        end
        _cx_paired(law) && return law.policy === :isotropic_paired_faces ? 15 : 16
        return law.policy === :isotropic_spectral ? 8 : 9
    end
    if haskey(c, :pressure) && c.pressure.policy === :scaled_power_v1
        return 17 + _cx_diffusive(c) + _cx_mixture(c)
    end
    return (haskey(c, :pressure) ? 2 : 1) + 2 * _cx_diffusive(c) + 2 * _cx_mixture(c)
end

function _cx_interval(T, dt, NB; allow_zero = false, cyclic = false)
    wide = _ch_duration(dt)
    # Keep the admitted value on its original side of a Float32 midpoint.
    h = T === Float64 ? wide : _ch_round_input(T, dt)
    allow_zero && _CH._particle_stored_zero(dt) && return zero(T)
    _cx_normal(h, "dt")
    _cx_normal(h / 2, "dt/2")
    cyclic ? _cx_normal(h / NB / 2, "CAM-CL half subdivision") :
    _cx_normal(h / NB / 6, "RK4 interval")
    return h
end

function _cx_check_array(a, n, ctx, dev)
    a isa CUDA.CuArray{<:Any,length(n),CUDA.DeviceMemory} && size(a) == n ||
        throw(DimensionMismatch("CUDA hybrid requires contiguous DeviceMemory of size $n"))
    CUDA.context(a) == ctx && CUDA.device(a) == dev ||
        throw(ArgumentError("CUDA hybrid storage belongs to another device or context"))
    a.data[]
    return nothing
end

function _cx_check_particles(ps, pair, ctx, dev)
    count = length(ps.weight)
    count <= _CH_INDEX_LIMIT ||
        throw(ArgumentError("CUDA hybrid particle count exceeds index limit"))
    isequal((ps.q, ps.m), pair) || throw(ArgumentError("CUDA hybrid species parameters changed"))
    for a in _cx_binding(ps)
        _ch_vector_binding(a, count, ctx, dev)
    end
end

function _cx_storage(st, species; rebind = false, extra = ())
    n = st.g.n
    axes(species) == axes(st.species) == axes(st.bindings) == axes(st.motion) ||
        throw(ArgumentError("CUDA hybrid population layout changed"))
    length(species) == length(st.owners) == length(st.configuration.scalars) ||
        throw(ArgumentError("population count changed"))
    arrays = Any[]
    for (i, ps) in enumerate(species)
        ps === st.species[i] === st.owners[i] ||
            throw(ArgumentError("CUDA hybrid population order changed"))
        _cx_check_particles(ps, st.configuration.scalars[i], st.context, st.device)
        leaves = _cx_binding(ps)
        rebind ||
            leaves === st.bindings[i] ||
            throw(ArgumentError("CUDA hybrid particle leaves changed"))
        append!(arrays, leaves)
        w = st.motion[i]
        offsets = w.offsets
        tails = offsets === nothing ? () : Iterators.flatten(values(offsets))
        for a in (_ch_motion_arrays(w)..., tails...)
            _ch_vector_binding(a, rebind ? length(a) : length(ps.weight), st.context, st.device)
            push!(arrays, a)
        end
    end
    fft = st.fourier
    for a in (
        _ch_field_arrays(st.fields)...,
        _ch_field_arrays(st.candidate)...,
        (st.fields.Eforce === nothing ? () : st.fields.Eforce)...,
        (st.candidate.Eforce === nothing ? () : st.candidate.Eforce)...,
        _cx_accumulator_arrays(st.fields)...,
        _cx_accumulator_arrays(st.candidate)...,
        _cx_opening_arrays(st.fields.opening)...,
        _cx_opening_arrays(st.candidate.opening)...,
        _cx_cgl_arrays(st.fields.gyrotropic)...,
        _cx_cgl_arrays(st.candidate.gyrotropic)...,
        _cx_drag_storage(st.fields.friction)...,
        _cx_drag_storage(st.candidate.friction)...,
        _cx_grid_work(st.work)...,
        fft.inputs...,
        fft.accumulator,
        extra...,
    )
        _cx_check_array(a, n, st.context, st.device)
        push!(arrays, a)
    end
    for (ik, nk) in zip(st.g.ik, n)
        _cx_check_array(ik, (nk,), st.context, st.device)
        push!(arrays, ik)
    end
    if st.g.full !== nothing
        for (k, nk) in zip(st.g.full, n)
            _cx_check_array(k, (nk,), st.context, st.device)
            push!(arrays, k)
        end
    end
    for plan in (fft.forward, fft.inverse)
        plan.ctx == st.context &&
            plan.input_size == n &&
            plan.output_size == n &&
            Tuple(plan.region) == ntuple(identity, length(n)) &&
            _cuda_fft_handle_active(plan.handle) ||
            throw(ArgumentError("CUDA hybrid FFT plan context/shape/handle changed"))
    end
    _ch_vector_binding(fft.decision, 4, st.context, st.device)
    push!(arrays, fft.decision)
    _ch_vector_binding(st.status, 3, st.context, st.device)
    push!(arrays, st.status)
    _ch_independent(arrays)
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("CUDA hybrid requires nearest rounding and gradual underflow"))
    return arrays
end

_CH.cuda_hybrid_stepper(n::Tuple, L::Tuple, model::_CXModel, species::AbstractVector; kwargs...) =
    _cx_stepper(n, L, model, species; kwargs...)
_CH.cuda_hybrid_stepper(
    n::Tuple,
    L::Tuple,
    model::Union{_CXModel,_CHModel},
    ps::_CH.ParticleSet;
    kwargs...,
) = _CH.cuda_hybrid_stepper(n, L, model, [ps]; kwargs...)

function _cx_stepper(
    n::Tuple,
    L::Tuple,
    model,
    species,
    cyclic::Bool = false;
    dt::Real,
    NB::Integer = 1,
    shape = _CH.CIC(),
    B = nothing,
    pe = nothing,
    heat_operator = nothing,
    species_drag = nothing,
    polytropic_power = nothing,
    particle_coordinates = nothing,
)
    D = length(n)
    Sys.WORD_SIZE == 64 &&
        1 <= D <= 3 &&
        length(L) == D &&
        all(k -> k isa Integer && 2 <= k <= _CH_INDEX_LIMIT, n) || throw(
        ArgumentError("CUDA hybrid requires one to three periodic axes with at least two cells"),
    )
    T = typeof(L[1])
    T <: _CXReal && L isa NTuple{D,T} ||
        throw(ArgumentError("CUDA hybrid lengths require matching Float32 or Float64"))
    n = map(Int, n)
    prod(big.(n)) <= _CH_INDEX_LIMIT && all(k -> k <= maxintfloat(T), n) ||
        throw(ArgumentError("CUDA hybrid grid exceeds the particle chart index domain"))
    shape isa Union{_CH.NGP,_CH.CIC,_CH.TSC,_CH.PCS} ||
        throw(ArgumentError("unsupported CUDA hybrid particle shape"))
    iszero(model.de2) || throw(ArgumentError("Cartesian CUDA hybrid requires massless electrons"))
    closure = if polytropic_power === nothing
        _cx_closure(T, model.closure)
    else
        polytropic_power === :scaled && model.closure isa _CH.PolytropicElectrons ||
            throw(ArgumentError("polytropic_power requires :scaled and PolytropicElectrons"))
        _cx_scaled_pressure(T, model.closure)
    end
    if particle_coordinates !== nothing
        T === Float32 && particle_coordinates === :compensated ||
            throw(ArgumentError("particle_coordinates requires :compensated on a Float32 grid"))
        closure = (; closure..., particle_coordinates)
    end
    if _cx_cgl(closure)
        B === nothing && throw(ArgumentError("Cartesian CGL requires an initial magnetic field"))
        iszero(model.η) && iszero(model.ηH) ||
            throw(ArgumentError("Cartesian CGL requires ideal Ohm"))
    end
    if heat_operator === :paired_faces
        _cx_conducting(closure) && !_cx_limited(closure.adiabatic) ||
            throw(ArgumentError("CUDA paired faces require a constant conductivity closure"))
        a = closure.adiabatic
        policy =
            a.policy === :isotropic_spectral ? :isotropic_paired_faces : :field_aligned_paired_faces
        closure = (; closure..., adiabatic = (; a..., policy))
    elseif heat_operator !== nothing
        _cx_conducting(closure) && heat_operator === :spectral ||
            throw(ArgumentError("Cartesian CUDA heat_operator requires :spectral or :paired_faces"))
    end
    if _cx_transport(closure)
        iszero(model.ηH) ||
            throw(ArgumentError("Cartesian CUDA transport requires zero hyperresistivity"))
        iszero(model.η) ||
            length(species) == 1 ||
            throw(ArgumentError("Cartesian CUDA Ohmic transport requires one ion species"))
    elseif _cx_live(closure)
        iszero(model.η) && iszero(model.ηH) ||
            throw(ArgumentError("Cartesian electron pressure evolution requires ideal Ohm"))
    elseif pe !== nothing
        throw(ArgumentError("Cartesian CUDA pe requires an evolving pressure closure"))
    end
    floor = _cx_normal(T(model.nfloor), "density floor")
    1 <= NB <= typemax(Int) || throw(ArgumentError("CUDA hybrid requires a positive NB"))
    h = _cx_interval(T, dt, Int(NB); cyclic)
    P = _CXParticle{D,T}
    axes(species, 1) == Base.OneTo(length(species)) &&
        !isempty(species) &&
        all(ps -> ps isa P, species) ||
        throw(ArgumentError("CUDA hybrid requires matching DeviceMemory species"))
    rows = P[ps for ps in species]
    ctx, dev = CUDA.context(rows[1].weight), CUDA.device(rows[1].weight)
    for ps in rows
        _cx_normal(ps.q, "charge")
        _cx_normal(ps.m, "mass")
        _cx_normal(ps.q / ps.m, "charge to mass ratio")
        _cx_check_particles(ps, (ps.q, ps.m), ctx, dev)
    end
    arrays = Any[a for ps in rows for a in _cx_binding(ps)]
    if B !== nothing
        B isa NTuple{3,CUDA.CuArray{T,D,CUDA.DeviceMemory}} ||
            throw(ArgumentError("CUDA hybrid requires three matching device magnetic arrays"))
        foreach(a -> _cx_check_array(a, n, ctx, dev), B)
        append!(arrays, B)
    end
    if pe !== nothing
        pe isa CUDA.CuArray{T,D,CUDA.DeviceMemory} ||
            throw(ArgumentError("CUDA hybrid pe requires matching DeviceMemory pressure"))
        _cx_check_array(pe, n, ctx, dev)
        push!(arrays, pe)
    end
    _ch_independent(arrays)
    foreach(x -> _cx_normal(x, "domain length"), L)
    m = _CH.SpectralOperators._fourier_metadata(n, L)
    foreach(x -> _cx_normal(x, "cell width"), m.dx)
    volume = _cx_normal(_cx_cell_volume(m.dx), "cell volume")
    gain = sum(k -> maximum(abs, k), m.kvec)
    _ch_supported(gain) || throw(ArgumentError("CUDA hybrid invalid Fourier gain"))
    transport, diffusion = _cx_diffusion(T, model, m, rows, h, Int(NB), species_drag)
    config = (;
        n,
        L,
        dx = m.dx,
        dt = h,
        NB = Int(NB),
        closure...,
        transport...,
        nfloor = floor,
        shape = nameof(typeof(shape)),
        scalars = Tuple((ps.q, ps.m) for ps in rows),
        interval_policy = _CH_INTERVAL_POLICY,
    )
    CUDA.functional() && CUDA.cuFFT.functional() ||
        throw(ArgumentError("CUDA hybrid needs working CUDA and cuFFT"))
    CUDA.context()
    CUDA.stream()
    return CUDA.context!(ctx) do
        stream = CUDA.CuStream()
        _ch_scope(ctx, stream) do
            ik = map(k -> _CXVector{Complex{T}}(k), m.ik)
            hyper = _cx_hyper(config)
            full = hyper ? map(k -> _CXVector{T}(k), m.kfull) : nothing
            heat = _cx_heat_metadata(m, config)
            g = (; n, L, dx = m.dx, ik, gain, volume, full, diffusion, heat)
            fields, candidate = _cx_fields(T, n, config), _cx_fields(T, n, config)
            foreach(a -> fill!(a, zero(T)), _ch_field_arrays(fields))
            B === nothing || foreach(copyto!, fields.B, B)
            pe === nothing || copyto!(fields.pe, pe)
            motion = [_cx_motion(Val(D), T, length(ps.weight), config) for ps in rows]
            work = (
                adiabatic = _cx_pressure_work(T, n, config),
                gyrotropic = _cx_cgl_work(T, n, config),
                friction = _cx_friction(T, n, config),
                raw = ntuple(_ -> _cx_array(Float64, n), 4),
                frozen_n = _cx_array(T, n),
                frozen_ui = _cx_vectors(T, n),
                pe = _cx_array(T, n),
                gradp = ntuple(_ -> _cx_array(T, n), _cx_cgl(config) ? 3 : D),
                ninv = _cx_array(T, n),
                trial = _cx_vectors(T, n),
                E = _cx_vectors(T, n),
                J = _cx_vectors(T, n),
                lap = hyper ? _cx_vectors(T, n) : nothing,
                # CAM-CL overwrites one rate at each magnetic kick.
                rates = ntuple(_ -> _cx_vectors(T, n), cyclic ? 1 : 4),
            )
            inputs = _cx_vectors(Complex{T}, n)
            accumulator = _cx_array(Complex{T}, n)
            dims = ntuple(identity, D)
            fft = (;
                inputs,
                accumulator,
                decision = _cx_array(T, (4,)),
                legacy = Ref(false),
                forward = CUDA.cuFFT.plan_fft!(inputs[1], dims),
                inverse = CUDA.cuFFT.plan_bfft!(accumulator, dims),
            )
            st = _CartesianHybrid{
                D,
                T,
                P,
                typeof(g),
                typeof(shape),
                typeof(config),
                typeof(fields),
                eltype(motion),
                typeof(work),
                typeof(fft),
            }(
                g,
                shape,
                config,
                h,
                Int(NB),
                rows,
                Tuple(rows),
                Tuple[_cx_binding(ps) for ps in rows],
                fields,
                candidate,
                motion,
                work,
                fft,
                _CHStatus(undef, 3),
                ctx,
                dev,
                stream,
                Threads.Atomic{Bool}(false),
                false,
                false,
                false,
                false,
                zero(T),
                0,
                zero(T),
                nothing,
                _CH_POLICY,
            )
            _cx_storage(st, rows)
            _cx_values(st, rows)
            _cx_magnetic(st, fields.B)
            _cx_live(config) &&
                _ch_launch!(st, "initial pressure", _cht_pressure_values!, prod(n), fields.pe)
            st
        end
    end
end

function _cx_values(st, species, motion = nothing)
    for (s, ps) in enumerate(species)
        offsets = motion === nothing ? nothing : motion[s].offsets
        _ch_launch!(
            st,
            "particle values",
            _cx_particles!,
            length(ps.weight),
            ps.x,
            ps.v,
            ps.weight,
            st.g.L,
            offsets === nothing ? nothing : offsets.accepted,
            st.primed,
        )
    end
end

function _cx_magnetic(st, B)
    _ch_launch!(st, "magnetic field", _ch_vector_values!, length(B[1]), B)
    _cx_direction(st, B)
    if length(st.g.n) == 1
        minimum(B[1]) == maximum(B[1]) ||
            throw(ArgumentError("CUDA hybrid requires constant axial field in D1"))
    end
end

function _cx_field_values(st, f)
    _ch_launch!(
        st,
        "physical fields",
        _ch_field_values!,
        length(f.n),
        _ch_field_arrays(f),
        f.n,
        f.pe,
        f.ninv,
        st.configuration.nfloor,
        true,
    )
    if f.friction !== nothing
        _ch_launch!(
            st,
            "species friction",
            _ch_vector_values!,
            length(f.n),
            _cx_drag_arrays(f.friction),
        )
    end
    length(st.g.n) == 1 ? _cx_magnetic(st, f.B) : _cx_direction(st, f.B)
end

@inline _cx_absmax(x, y) = max(abs(x), abs(y))

function _cx_spectral!(
    st,
    out,
    field,
    ::Val{Operation} = Val(:first);
    source = nothing,
) where {Operation}
    fft = st.fourier
    T = eltype(field[1])
    n = length(field[1])
    gain = Operation === :laplacian ? st.g.diffusion.laplace_gain : st.g.gain
    safe = _CH.SpectralOperators._fft_safe_magnitude(T, n, gain)
    inputs = ntuple(i -> fft.inputs[i], length(field))
    op = Operation === :first && length(field) == 3 ? Val(:curl) : Val(Operation)
    fill!(st.status, Int64(0))
    scale = _ch_fft_decision!(st, first(inputs), field, safe, op)
    for j in eachindex(field)
        if source === nothing
            _ch_centered_forward!(st, inputs[j], field[j], op, j)
        else
            _ch_enqueue!(
                st,
                "transport curl",
                _cx_curl_input!,
                n,
                inputs[j],
                field[j],
                scale,
                j,
                source,
            )
            LinearAlgebra.mul!(inputs[j], fft.forward, inputs[j])
        end
    end
    _cx_derivatives!(st, out, inputs, scale, Val(Operation))
    _ch_status!(st.status, st.stream, "Cartesian derivative")
end

function _cx_derivatives!(
    st,
    out,
    inputs,
    scale,
    ::Val{Operation},
    components = eachindex(out),
) where {Operation}
    T = eltype(first(out))
    fft = st.fourier
    n = length(fft.accumulator)
    for c in components
        f, symbols = if Operation === :laplacian
            (_cx_laplace_modes!, st.g.full)
        elseif Operation === :divergence
            (_cx_divergence_mode!, st.g.ik)
        else
            (_cx_mode!, st.g.ik)
        end
        _ch_enqueue!(st, "Cartesian derivative", f, n, fft.accumulator, inputs, symbols, c)
        LinearAlgebra.mul!(fft.accumulator, fft.inverse, fft.accumulator)
        _ch_enqueue!(
            st,
            "Fourier inverse",
            scale isa Real ? _ch_fft_store! : _ch_centered_store!,
            n,
            out[c],
            fft.accumulator,
            one(T) / n,
            scale,
        )
    end
    return nothing
end

function _cx_moments!(st, n, ui, drag, species, positions, velocities)
    raw = st.work.raw
    out = (n, ui...)
    foreach(a -> fill!(a, zero(eltype(a))), out)
    foreach(a -> fill!(a, zero(eltype(a))), _cx_drag_storage(drag))
    for (s, (ps, x, v)) in enumerate(zip(species, positions, velocities))
        isempty(ps.weight) && continue
        foreach(a -> fill!(a, zero(eltype(a))), raw)
        _ch_launch!(
            st,
            "deposit",
            _cx_deposit!,
            length(ps.weight),
            raw,
            x,
            v,
            ps.weight,
            st.g.dx,
            st.g.n,
            _cx_kernel_shape(st),
        )
        accumulate! = eltype(n) === Float32 ? _cx_accumulate32! : _ch_accumulate!
        _ch_launch!(st, "moments", accumulate!, length(n), out, raw, ps.q, st.g.volume)
        drag === nothing && continue
        _ch_launch!(
            st,
            "Cartesian species moments",
            _ch_species_moments!,
            length(n),
            drag.parts[s],
            drag.slips[s],
            drag.total,
            raw,
            ps.q,
            st.configuration.charge_ratios[s],
            st.g.volume,
            _ch_friction_reference(st.work),
        )
    end
    current = drag === nothing ? nothing : Base.tail(raw)
    _ch_launch!(
        st,
        "density/ion velocity",
        _ch_normalize!,
        length(n),
        n,
        ui,
        st.configuration.nfloor,
        current,
    )
    drag === nothing && return nothing
    for s in eachindex(species)
        _ch_launch!(
            st,
            "Cartesian species friction",
            _ch_mix_friction!,
            length(n),
            drag.parts[s],
            drag.slips[s],
            drag.field,
            n,
            ui,
            current,
            _ch_friction_reference(st.work),
            drag.total,
            st.configuration.charge_ratios[s],
        )
    end
    return nothing
end

function _cx_pressure!(st, f, n)
    if _cx_live(st.configuration)
        _ch_launch!(
            st,
            "electron pressure",
            _cht_density_inverse!,
            length(n),
            f.ninv,
            n,
            f.pe,
            st.configuration.nfloor,
        )
        return _cx_spectral!(st, f.gradp, (f.pe,))
    end
    _ch_launch!(
        st,
        "pressure",
        _ch_pressure!,
        length(n),
        f.pe,
        f.ninv,
        n,
        _cx_law(st.configuration),
        st.configuration.nfloor,
    )
    _cx_spectral!(st, f.gradp, (f.pe,))
end

function _cx_ohm!(
    st,
    f,
    B,
    u,
    drag = f.friction,
    force = get(f, :Eforce, nothing),
    legacy = st.legacy_recoil,
)
    _cx_spectral!(st, f.J, B)
    z = zero(st.dt)
    lap = _cx_current_laplacian!(st, f.J)
    _ch_launch!(
        st,
        "Ohm",
        _ch_ohm!,
        length(f.pe),
        f.E,
        u,
        B,
        f.J,
        f.gradp,
        f.ninv,
        get(st.configuration, :eta, z),
        get(st.configuration, :etaH, z),
        lap,
        drag === nothing ? nothing : drag.field,
        force,
        Val(_cx_separate_force(st.configuration) && !legacy),
    )
end

function _ch_rhs!(st::_CartesianHybrid, out, B, policy = _cx_policy(st))
    w = st.work
    w.gyrotropic === nothing || _cx_cgl_force!(st, w, w.frozen_n, B, policy)
    return _cx_frozen_rhs!(st, out, B, w.frozen_ui)
end

function _cx_frozen_rhs!(st, out, B, velocity)
    w = st.work
    _cx_ohm!(st, w, B, velocity)
    c = st.configuration
    source =
        _cx_prescribed_recoil(c) && !st.legacy_recoil ?
        (velocity, B, w.J, w.gradp, w.ninv, c.eta, c.etaH, w.lap) : nothing
    _cx_spectral!(st, out, w.E; source)
    _ch_launch!(st, "Faraday", _ch_negate!, length(w.pe), out)
end

function _cx_endpoint!(st, f, rows, positions, velocities, legacy = st.legacy_recoil)
    _cx_moments!(st, f.n, f.ui, f.friction, rows, positions, velocities)
    if f.gyrotropic === nothing
        _cx_pressure!(st, f, f.n)
    else
        _cx_cgl_force!(st, f, f.n, f.B)
    end
    _cx_ohm!(st, f, f.B, f.ui, f.friction, f.Eforce, legacy)
    _cx_field_values(st, f)
end

function _cx_chart(st, x, motion, phase::Symbol)
    _cx_compensated(st.configuration) || return x
    offsets = getproperty(motion.offsets, phase)
    return map(x, offsets, st.g.L) do coordinate, residual, width
        # Spectral implicit EM schemas 1–4 replay charge and current
        # exactly, including rounding the coordinate before subtraction.
        if st isa _CH.CUDAImplicitEMPICStepper
            return (; coordinate, residual, width, rounded_quotient = nothing)
        end
        (; coordinate, residual, width)
    end
end

function _cx_gather!(st, w, x, f, ion_E)
    for (a, b) in ((w.Ep, ion_E), (w.Bp, f.B))
        _ch_launch!(
            st,
            "Cartesian gather",
            _cx_gather!,
            length(a[1]),
            a,
            b,
            x,
            st.g.dx,
            st.g.n,
            _cx_kernel_shape(st),
        )
    end
end

function _cx_push!(st, ps, w, h, kick, ion_E)
    isempty(ps.weight) && return
    factor = _CH._BorisSpeciesFactors(ps.q, ps.m, ps.q / ps.m)
    _cx_gather!(st, w, _cx_chart(st, ps.x, w, :accepted), st.fields, ion_E)
    if !st.primed
        _ch_euler_stage!(st, w, w.v, ps.v, factor, Val(:prime), h)
    end
    v = st.primed ? ps.v : w.v
    hk = factor.qm * kick / 2
    scales = _ch_scales(st, w, v, hk, Val(:boris))
    admitted, bound = _ch_boris_admission(st, w, v, hk, factor, kick, scales)
    admitted && _CH._coordinate_batch_certified(maximum(st.g.L), h, bound) ||
        throw(ArgumentError("CUDA hybrid Boris/drift needs unavailable native completion"))
    _ch_launch!(
        st,
        "Boris drift",
        _cx_boris!,
        length(ps.weight),
        w.x,
        w.v,
        w.xmid,
        ps.x,
        v,
        w.Ep,
        w.Bp,
        factor.qm,
        kick,
        h,
        st.g.L,
        w.offsets,
    )
end

function _cx_phase(time::T, step, last, primed) where {T}
    step isa Int && primed isa Bool && last isa T && isfinite(time) && step >= 0 ||
        throw(ArgumentError("invalid Cartesian hybrid clock"))
    if step == 0
        !primed && iszero(time) && iszero(last) || throw(ArgumentError("invalid unprimed phase"))
    else
        primed && _CH._resolved_step_clock_interval(time, step, last) ||
            throw(ArgumentError("invalid Cartesian hybrid half-step phase"))
        _cx_normal(last / 2, "previous half step")
    end
end

function _cx_boundary(st, species; cyclic = false, extra = ())
    st.initialized || throw(ArgumentError("CUDA hybrid is not initialized"))
    _cx_phase(st.time, st.step, st.last_dt, st.primed)
    cyclic || _ch_rk4_clock(st.time, st.step, st.last_dt, st.NB)
    _cx_check_rates(st, st.step, st.last_dt, st.last_dissipation)
    _cx_storage(st, species; extra)
    _cx_values(st, species, st.motion)
    _cx_field_values(st, st.fields)
    if haskey(st.fields, :pressure_error)
        _ch_launch!(
            st,
            "pressure accumulator",
            _cx_check_accumulator!,
            length(st.fields.pe),
            st.fields.pe,
            st.fields.pressure_error,
            !st.primed,
        )
    end
end

function _cx_commit!(
    st,
    rows,
    bindings,
    motion,
    time,
    step,
    last,
    rates = nothing,
    policy = _cx_policy(st),
)
    for (ps, r) in zip(st.species, rows)
        ps.x, ps.v, ps.weight, ps.id, ps.tag = r.x, r.v, r.weight, r.id, r.tag
    end
    st.bindings = bindings
    st.motion = motion
    st.fields, st.candidate = st.candidate, st.fields
    st.time, st.step, st.last_dt = time, step, last
    st.last_dissipation = rates
    st.last_policy = policy
    st.initialized = true
    st.primed = step != 0
    return st
end

function _CH.init!(st::_CartesianHybrid{D,T}, species::AbstractVector = st.species) where {D,T}
    _ch_acquire(st)
    try
        prepared = _ch_fourier_scope(st, false) do
            _cx_storage(st, species; rebind = true)
            _cx_values(st, species)
            _cx_magnetic(st, st.fields.B)
            foreach(copyto!, st.candidate.B, st.fields.B)
            rows = st.species
            motion = [_cx_motion(Val(D), T, length(ps.weight), st.configuration) for ps in rows]
            f = st.candidate
            f.opening === nothing || copyto!(f.pe, st.fields.pe)
            positions = map((ps, m) -> _cx_chart(st, ps.x, m, :accepted), rows, motion)
            _cx_ngp_scope(st, false) do
                _cx_endpoint!(st, f, rows, positions, map(ps -> ps.v, rows), false)
            end
            if f.opening !== nothing
                haskey(f, :pressure_error) && fill!(f.pressure_error, 0.0)
                foreach(copyto!, _cx_opening_arrays(f.opening), _cx_opening_arrays(f))
            elseif f.gyrotropic !== nothing
                _cx_cgl_open!(f.gyrotropic.opening, f.B, f.n, f.ui)
            end
            CUDA.synchronize(st.stream)
            (rows, Tuple[_cx_binding(ps) for ps in rows], motion, zero(T), 0, zero(T))
        end
        st.rounded_ngp = false
        st.legacy_recoil = false
        st.fourier.legacy[] = false
        return _cx_commit!(st, prepared...)
    finally
        _ch_release(st)
    end
end

# Both field advances close with the same two Ohm evaluations and
# integer velocity predictor. Prepare replacements before committing.
function _cx_finish!(
    st::_CartesianHybrid{D,T,P},
    rows,
    positions,
    velocities,
    time,
    step,
    h,
    rates,
) where {D,T,P}
    f = st.candidate
    _cx_endpoint!(st, f, rows, positions, velocities)
    for (s, (ps, m)) in enumerate(zip(rows, st.motion))
        ion_E = _cx_ion_field!(st, f, s)
        isempty(ps.weight) && continue
        _cx_gather!(st, m, positions[s], f, ion_E)
        factor = _CH._BorisSpeciesFactors(ps.q, ps.m, ps.q / ps.m)
        _ch_euler_stage!(st, m, m.vpred, m.v, factor, Val(:predict), h)
    end
    _cx_endpoint!(st, f, rows, positions, map(m -> m.vpred, st.motion))
    replacements = P[
        _CH.ParticleSet{D,T}(m.x, m.v, ps.weight, ps.id, ps.tag, ps.q, ps.m) for
        (m, ps) in zip(st.motion, rows)
    ]
    recycled = [
        merge(m, (x = ps.x, v = ps.v, offsets = _cx_recycle_offsets(m.offsets))) for
        (m, ps) in zip(st.motion, rows)
    ]
    CUDA.synchronize(st.stream)
    (replacements, Tuple[_cx_binding(ps) for ps in replacements], recycled, time, step, h, rates)
end

function _CH.step!(
    st::_CartesianHybrid{D,T,P},
    species::AbstractVector = st.species;
    dt::Real = st.dt,
) where {D,T,P}
    _ch_acquire(st)
    try
        h = _cx_interval(T, dt, st.NB; allow_zero = true)
        prepared = _ch_scope(st) do
            _cx_boundary(st, species)
            iszero(h) && return nothing
            time, step = _CH._validated_step_clock(st.time, st.step, h)
            kick = st.primed ? _cx_normal(st.last_dt / 2 + h / 2, "kick") : h
            rows = st.species
            for (s, (ps, m)) in enumerate(zip(rows, st.motion))
                ion_E = _cx_ion_field!(st, st.fields, s; opening = true)
                _cx_push!(st, ps, m, h, kick, ion_E)
            end
            w, f = st.work, st.candidate
            positions = map(m -> _cx_chart(st, m.x, m, :proposed), st.motion)
            velocities = map(m -> m.v, st.motion)
            phase = f.opening
            _cx_moments!(
                st,
                phase === nothing ? w.frozen_n : phase.n,
                phase === nothing ? w.frozen_ui : phase.ui,
                w.friction,
                rows,
                map(m -> _cx_chart(st, m.xmid, m, :middle), st.motion),
                velocities,
            )
            rates = if phase === nothing
                if f.gyrotropic === nothing
                    _cx_pressure!(st, w, w.frozen_n)
                else
                    _cx_cgl_open!(f.gyrotropic.opening, st.fields.B, w.frozen_n, w.frozen_ui)
                end
                foreach(copyto!, f.B, st.fields.B)
                frozen = _cx_frozen_rates(st, f.B, h)
                _ch_advance_B!(st, f.B, h)
                frozen
            else
                foreach(copyto!, phase.B, st.fields.B)
                copyto!(phase.pe, st.fields.pe)
                haskey(phase, :pressure_error) &&
                    copyto!(phase.pressure_error, st.fields.pressure_error)
                _cx_evolve_pressure!(
                    st,
                    f.B,
                    f.pe,
                    phase,
                    h;
                    wide = get(f, :pressure_error, nothing),
                )
            end
            _cx_finish!(st, rows, positions, velocities, time, step, h, rates)
        end
        return prepared === nothing ? st : _cx_commit!(st, prepared...)
    finally
        _ch_release(st)
    end
end
