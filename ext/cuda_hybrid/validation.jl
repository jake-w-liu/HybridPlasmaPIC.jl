# cuFFT stores its released sentinel in an integer cufftHandle. The pointer
# C_NULL and the integer zero are different values in a Julia comparison.
_cuda_fft_handle_active(handle) = !iszero(handle)

# Scalar bit admission is also used by the device kernels. No FP zero comparison
# may erase a forbidden stored subnormal before its range classification.
@inline _ch_bits(x::Float64) = reinterpret(UInt64, x) & 0x7fffffffffffffff
@inline _ch_zero(x::Float64) = _ch_bits(x) == 0
@inline _ch_supported(x::Float64) =
    _ch_bits(x) == 0 || 0x0010000000000000 <= _ch_bits(x) < 0x7ff0000000000000

function _ch_positive(name, x::Float64)
    _ch_supported(x) && x > 0 ||
        throw(ArgumentError("CUDA hybrid $name must be positive normal Float64"))
    return x
end

function _ch_validate_closure(closure::_CH.IsothermalElectrons{Float64})
    _ch_supported(closure.Te) && closure.Te >= 0 ||
        throw(ArgumentError("CUDA hybrid Te must be zero or positive normal Float64"))
    return nothing
end

function _ch_validate_closure(closure::_CH.PolytropicElectrons{Float64})
    isequal(closure.γ, 2.0) ||
        throw(ArgumentError("CUDA hybrid polytropic electrons require represented gamma = 2"))
    _ch_supported(closure.pe0) && closure.pe0 >= 0 ||
        throw(ArgumentError("CUDA hybrid pe0 must be zero or positive normal Float64"))
    _ch_positive("polytropic reference density n0", closure.n0)
    return nothing
end

function _ch_validate_closure(closure::_CH.FieldAlignedConductingElectrons{Float64})
    _ch_supported(closure.γ) &&
        closure.γ > 1 &&
        all(x -> _ch_supported(x) && x >= 0, (closure.κ_parallel, closure.κ_perpendicular)) ||
        throw(
            ArgumentError(
                "CUDA hybrid conduction requires represented γ>1 and normal or zero conductivities",
            ),
        )
    return nothing
end

function _ch_validate_closure(closure::_CH.CGLElectrons{Float64})
    all(x -> _ch_supported(x) && x >= 0, (closure.Cperp, closure.Cpar)) || throw(
        ArgumentError("CUDA hybrid requires normal or zero nonnegative CGL invariant coefficients"),
    )
    return nothing
end

_ch_dissipative(model::_CHModel) = !_ch_zero(model.η) || !_ch_zero(model.ηH)

function _ch_model(model::_CHModel)
    _ch_validate_closure(model.closure)
    _ch_positive("nfloor", model.nfloor)
    all(x -> _ch_supported(x) && x >= 0, (model.η, model.ηH)) ||
        throw(ArgumentError("CUDA hybrid η and ηH must be zero or nonnegative normal Float64"))
    _cht_live(model.closure) &&
        _ch_dissipative(model) &&
        throw(ArgumentError("CUDA hybrid field-aligned conduction requires ideal Ohm coefficients"))
    _chg_active(model.closure) &&
        _ch_dissipative(model) &&
        throw(ArgumentError("CUDA hybrid CGL requires ideal Ohm coefficients"))
    _ch_zero(model.de2) || throw(ArgumentError("CUDA hybrid requires de2 = 0"))
    return nothing
end

function _ch_diffusion_decay(odd, model)
    _ch_dissipative(model) || return zero(Rational{BigInt})
    Q = _CH._exact_rational
    k2 = Q(odd)^2
    return k2 * (Q(model.η) + Q(model.ηH) * k2)
end

function _ch_dissipation_grid(metadata, model)
    odd = maximum(abs, metadata.kvec[1])
    hyper = !_ch_zero(model.ηH)
    laplace_gain = if hyper
        all(_ch_supported, metadata.kfull[1]) ||
            throw(ArgumentError("CUDA hybrid Laplacian wavenumbers must be zero or normal"))
        _ch_positive(
            "largest squared full wavenumber",
            _CH.SpectralOperators._laplacian_gain(metadata.kfull),
        )
    else
        0.0
    end
    # kvec is kfull with the even-grid Nyquist entry set to zero. The two
    # curls suppress that entry, so the largest active k gives the decay bound.
    return (; odd, hyper, laplace_gain, decay = _ch_diffusion_decay(odd, model))
end

function _ch_dissipation_interval(decay, h, NB)
    a = _CH._exact_rational(h / NB) * decay
    a < 557 // 200 ||
        throw(ArgumentError("CUDA hybrid magnetic substep exceeds the strict RK4 diffusion bound"))
    return a
end

function _ch_mixed_interval(g, h, NB, rates::_CHDissipationRates)
    _ch_supported(rates.axial_speed) &&
        rates.axial_speed >= 0 &&
        _ch_supported(rates.axial_field) &&
        rates.axial_field >= 0 &&
        _ch_supported(rates.inverse_density) &&
        rates.inverse_density > 0 ||
        throw(ArgumentError("CUDA hybrid frozen magnetic stability scales are invalid"))
    Q = _CH._exact_rational
    a = _ch_dissipation_interval(g.decay, h, NB)
    k = Q(g.gain)
    # D1 frozen-moment advection is -∂x(ui_x * B_perp). The Hall operator
    # is a signed rotation of ∂x((Bx/n) * ∂x(B_perp)).
    frequency = k * Q(rates.axial_speed) + k^2 * Q(rates.axial_field) * Q(rates.inverse_density)
    b = Q(h / NB) * frequency
    return _ch_rk4_stability(a, b)
end

function _ch_rk4_stability(a, b)
    # The exact constant-coefficient RK4 polygon is shared with the
    # recommended_dt bound in abstract_integrator.jl.
    (3 // 10) * a + b < 14 // 5 &&
        (13 // 20) * a + (17 // 20) * b < 111 // 40 &&
        (17 // 20) * a + (13 // 20) * b < 111 // 40 &&
        a + (57 // 200) * b < 557 // 200 ||
        throw(ArgumentError("CUDA hybrid frozen magnetic substep exceeds the mixed RK4 bound"))
    return nothing
end

function _ch_dissipation_history(st, step, last, rates)
    if !_ch_dissipative(st.model) || iszero(step)
        rates === nothing || throw(
            ArgumentError("CUDA hybrid checkpoint or state has an unexpected diffusion receipt"),
        )
    else
        rates isa _CHDissipationRates ||
            throw(ArgumentError("CUDA hybrid advanced dissipative phase requires frozen rates"))
        _ch_fixed_step(last, st.NB)
        _ch_mixed_interval(st.g, last, st.NB, rates)
    end
    return nothing
end

# Round the exact ratio once. Converting its two integers first can
# shift a clock or source rate across a represented event boundary.
_ch_round_input(T, x) =
    x isa Rational && isfinite(x) ? _CH._from_exact(T, _CH._exact_rational(x)) : T(x)

function _ch_duration(dt::Real, fixed::Union{Nothing,Float64} = nothing)
    isfinite(dt) && _CH._stored_nonnegative(dt) ||
        throw(ArgumentError("CUDA hybrid dt must be finite and nonnegative"))
    value = _ch_round_input(Float64, dt)
    isfinite(value) || throw(ArgumentError("CUDA hybrid dt is not finite in Float64"))
    original_zero = _CH._particle_stored_zero(dt)
    original_zero ||
        !_ch_zero(value) ||
        throw(ArgumentError("CUDA hybrid nonzero dt converts to stored zero"))
    original_zero && return value
    _ch_positive("dt", value)
    fixed === nothing ||
        value == fixed ||
        throw(ArgumentError("CUDA hybrid requires its fixed saved dt"))
    return value
end

# Admits one positive step interval h together with every derived duration the
# step uses: h/2 (prime and predictor), h/NB and its RK4 tableau fractions.
function _ch_fixed_step(dt::Real, NB::Integer)
    h = _ch_duration(dt)
    _ch_positive("dt", h)
    1 <= NB <= typemax(Int) || throw(ArgumentError("CUDA hybrid NB must be a positive Int"))
    count = Int(NB)
    for (name, value) in (
        ("dt/2", h / 2),
        ("dt/NB", h / count),
        ("dt/NB/2", (h / count) / 2),
        ("dt/NB/6", (h / count) / 6),
    )
        _ch_positive(name, value)
    end
    return h, count
end

# The resident clocks start at zero, including CAM-CL and legacy files.
function _ch_phase(initialized, primed, time, count, last; ready = true)
    initialized isa Bool &&
        primed isa Bool &&
        time isa Float64 &&
        count isa Int &&
        last isa Float64 || throw(ArgumentError("CUDA hybrid phase has incorrect scalar types"))
    ready && !initialized && throw(ArgumentError("CUDA hybrid is not initialized"))
    isfinite(time) && time >= 0 && count >= 0 ||
        throw(ArgumentError("CUDA hybrid time/count must be finite and nonnegative"))
    if count == 0
        !primed && _ch_zero(time) && _ch_zero(last) ||
            throw(ArgumentError("CUDA hybrid count zero requires unprimed time0/last0"))
    else
        initialized &&
            primed &&
            _ch_supported(last) &&
            last > 0 &&
            _ch_supported(last / 2) &&
            last / 2 > 0 &&
            last <= time || throw(
            ArgumentError(
                "CUDA hybrid advanced phase requires primed normal last_dt≤time with normal last_dt/2",
            ),
        )
        count == 1 &&
            !isequal(time, last) &&
            throw(ArgumentError("CUDA hybrid first step must start at time zero"))
        _CH._resolved_step_clock_interval(time, count, last) ||
            throw(ArgumentError("CUDA hybrid last interval cannot reach its clock"))
    end
    return nothing
end

# A saved opening is the clock after step-1 accepted RK4 intervals.
# Checking only opening + last_dt can hide even a subnormal opening
# when the final step is much larger. Locate the first admissible
# interval at the actual rounded h/NB/6 boundary, then use monotonicity
# of floating-point addition to bound the preceding clock.
function _ch_rk4_minimum(::Type{T}, previous, NB) where {T}
    tiny = floatmin(T)
    h = (6 * tiny) * NB
    while h / NB / 6 < tiny
        h = nextfloat(h)
    end
    while prevfloat(h) / NB / 6 >= tiny
        h = prevfloat(h)
    end
    return _CH._fixed_step_replayed_time(h, previous, zero(T); saturate = true)
end

function _ch_rk4_opening(t::T, step, NB) where {T}
    step == 1 && return isequal(t, zero(T))
    return t >= _CH._resolved_clock_lower_bound(T, step - 1) &&
           t >= _ch_rk4_minimum(T, step - 1, NB)
end

# A checkpoint need not record the opening explicitly. A legal first
# interval must still fit before the last one, at this NB and precision.
# A rounded addition of a positive h advances by at most 2h. The
# conservative upper bound here avoids replay on ordinary clocks.
function _ch_rk4_clock(time::T, step, last, NB) where {T}
    iszero(step) && return nothing
    tiny = floatmin(T)
    last / NB / 6 >= tiny || throw(ArgumentError("CUDA hybrid RK4 interval is too small"))
    step == 1 && return nothing
    bound = (32 * tiny) * T(NB) * T(step - 1)
    bound < time && bound + last <= time && return nothing
    lower = _ch_rk4_minimum(T, step - 1, NB)
    lower < time && lower + last <= time ||
        throw(ArgumentError("CUDA hybrid RK4 clock cannot contain the preceding intervals"))
    return nothing
end

# Serial HybridStepper kick interval (extrapolated_leapfrog.jl `_step_hybrid!`):
# the first step primes by h/2 and kicks by h; later steps kick across the two
# adjacent half intervals with the same Float64 operation order.
_ch_kick_interval(primed::Bool, last::Float64, h::Float64) =
    primed ? _ch_positive("leapfrog kick interval", last / 2 + h / 2) : h

function _ch_acquire(st::_CH.CUDAHybridStepper)
    Threads.atomic_cas!(st.busy, false, true) == false ||
        throw(ArgumentError("CUDA hybrid already has an active operation"))
    return nothing
end
_ch_release(st::_CH.CUDAHybridStepper) = (Threads.atomic_xchg!(st.busy, false); nothing)

function _ch_scope(f, ctx, stream)
    # Materialize an actual caller scope, including on a previously unused task.
    CUDA.context()
    CUDA.stream()
    return CUDA.context!(ctx) do
        CUDA.stream!(stream) do
            f()
        end
    end
end
_ch_scope(f, st::_CH.CUDAHybridStepper) = _ch_scope(f, st.context, st.stream)

function _ch_leaf(a, n, ctx, dev)
    a isa Union{_CHF,_CHI,_CHT,_CHC,_CHStatus} ||
        throw(ArgumentError("CUDA hybrid requires ordinary contiguous DeviceMemory CuVectors"))
    return _ch_vector_binding(a, n, ctx, dev)
end

function _ch_vector_binding(a, n, ctx, dev)
    length(a) == n && axes(a, 1) == Base.OneTo(n) ||
        throw(DimensionMismatch("CUDA hybrid device leaf has a mismatched count"))
    CUDA.context(a) == ctx && CUDA.device(a) == dev ||
        throw(ArgumentError("CUDA hybrid leaves must share the bound context/device"))
    # Accessing the manager also rejects a freed reference before publication.
    a.data[]
    return nothing
end

function _ch_alias(a, b)
    return a === b || a.data[] === b.data[] || Base.mightalias(a, b)
end

@noinline _ch_overlap() =
    throw(ArgumentError("CUDA hybrid public/private/particle storage roles overlap"))

# Validation admits only dense numeric DeviceMemory CuArrays. Check backing
# identities as well as byte ranges, including different wrappers of one
# allocation and empty leaves. Query each pointer once, outside the sort.
function _ch_span(a::CUDA.CuArray)
    return (UInt(pointer(a)), UInt(sizeof(a)))
end

function _ch_independent(arrays)
    managers = Base.IdSet{Any}()
    sizehint!(managers, length(arrays))
    spans = Vector{Tuple{UInt,UInt}}(undef, length(arrays))
    for (i, a) in enumerate(arrays)
        owner = a.data[]
        owner in managers && _ch_overlap()
        push!(managers, owner)
        spans[i] = _ch_span(a)
    end
    # At equal addresses consider the longest range first. Use differences
    # so that the end address cannot wrap around at typemax(UInt).
    sort!(spans; by = p -> (first(p), ~last(p)))
    for i = 2:length(spans)
        start, bytes = spans[i-1]
        first(spans[i]) - start < bytes && _ch_overlap()
    end
    return nothing
end

function _ch_owned(st::_ResidentCUDAHybrid)
    arrays = Any[
        _ch_field_arrays(st.fields)...,
        _ch_field_arrays(st.candidate)...,
        something(st.fields.Eforce, ())...,
        something(st.candidate.Eforce, ())...,
        _ch_friction_storage(st.fields.friction)...,
        _ch_friction_storage(st.candidate.friction)...,
        _ch_work_arrays(st.work)...,
        _cht_arrays(st.thermal)...,
        _chg_arrays(st.cgl)...,
        st.fourier.input,
        st.fourier.accumulator,
        st.fourier.decision,
        _ch_grid_arrays(st.g)...,
        st.status,
    ]
    for w in st.motion
        append!(arrays, _ch_motion_arrays(w))
    end
    for ps in st.species
        append!(arrays, _ch_particle_leaves(ps))
    end
    return arrays
end

function _ch_storage(st::_ResidentCUDAHybrid, species; counts = true, binding = true)
    species isa AbstractVector &&
        axes(species, 1) == Base.OneTo(length(species)) &&
        length(species) == length(st.species) == length(st.owners) ||
        throw(ArgumentError("CUDA hybrid requires its bound ordered populations"))
    _ch_model(st.model)
    isequal(
        _ch_configuration(
            st.g,
            st.model,
            st.dt,
            st.NB,
            st.scalars,
            st.shape,
            _cht_spectral(st.thermal),
        ),
        st.configuration,
    ) || throw(ArgumentError("CUDA hybrid fixed configuration changed"))
    all(
        length(a) == length(st.species) for
        a in (st.scalars, st.factors, st.counts, st.binding, st.motion)
    ) || throw(ArgumentError("CUDA hybrid population workspace/binding layout changed"))
    st.cyclic ? _cc_default_step(st.dt, st.NB) : _ch_fixed_step(st.dt, st.NB)
    (st.thermal !== nothing) == _cht_live(st.model.closure) ||
        throw(ArgumentError("CUDA hybrid live pressure storage differs from its closure"))
    (st.cgl !== nothing) == _chg_active(st.model.closure) ||
        throw(ArgumentError("CUDA hybrid CGL storage differs from its closure"))
    hyper = !_ch_zero(st.model.ηH)
    ((st.g.full !== nothing) == hyper) && ((st.work.lapJ !== nothing) == hyper) ||
        throw(ArgumentError("CUDA hybrid Laplacian storage disagrees with its fixed coefficients"))
    st.g.decay == _ch_diffusion_decay(st.g.gain, st.model) || throw(
        ArgumentError("CUDA hybrid cached diffusion bound differs from the fixed configuration"),
    )
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("CUDA hybrid requires host nearest rounding and gradual underflow"))
    for (s, ps) in enumerate(species)
        ps === st.species[s] === st.owners[s] ||
            throw(ArgumentError("CUDA hybrid population object/order or storage type changed"))
        isequal((ps.q, ps.m), st.scalars[s]) ||
            throw(ArgumentError("CUDA hybrid original q/m must match construction"))
        n = length(ps.weight)
        0 <= n <= _CH_INDEX_LIMIT ||
            throw(ArgumentError("CUDA hybrid particle count exceeds its index domain"))
        counts &&
            n != st.counts[s] &&
            throw(ArgumentError("CUDA hybrid count changed; call init! explicitly"))
        leaves = _ch_binding(ps)
        binding &&
            !all(i -> leaves[i] === st.binding[s][i], eachindex(leaves)) &&
            throw(ArgumentError("CUDA hybrid particle leaves changed; call init! explicitly"))
        foreach(a -> _ch_leaf(a, counts ? n : length(a), st.context, st.device), leaves)
        factor = st.factors[s]
        isequal((factor.q, factor.m, factor.qm), (ps.q, ps.m, ps.q / ps.m)) ||
            throw(ArgumentError("CUDA hybrid original-factor cache changed"))
    end
    n = st.g.n[1]
    rubbing = _ch_friction_count(st.model, length(st.species))
    for f in (st.fields, st.candidate, st.work)
        friction = f.friction
        (friction === nothing ? 0 : length(friction.parts)) == rubbing &&
            (friction === nothing || length(friction.slips) == rubbing) ||
            throw(ArgumentError("CUDA hybrid friction storage differs from its species"))
    end
    for f in (st.fields, st.candidate)
        (f.Eforce !== nothing) == _ch_dissipative(st.model) ||
            throw(ArgumentError("CUDA hybrid ideal force storage differs from its model"))
        for a in (
            _ch_field_arrays(f)...,
            _ch_friction_storage(f.friction)...,
            something(f.Eforce, ())...,
        )
            _ch_leaf(a, n, st.context, st.device)
        end
    end
    for a in (_ch_work_arrays(st.work)..., _cht_arrays(st.thermal)..., _chg_arrays(st.cgl)...)
        _ch_leaf(a, n, st.context, st.device)
    end
    for (s, w) in enumerate(st.motion), a in _ch_motion_arrays(w)
        _ch_leaf(a, counts ? st.counts[s] : length(a), st.context, st.device)
    end
    for a in (st.fourier.input, st.fourier.accumulator, _ch_grid_arrays(st.g)...)
        _ch_leaf(a, n, st.context, st.device)
    end
    for plan in (st.fourier.forward, st.fourier.inverse)
        plan.ctx == st.context &&
            plan.input_size == st.g.n &&
            plan.output_size == st.g.n &&
            plan.region == (1,) &&
            _cuda_fft_handle_active(plan.handle) ||
            throw(ArgumentError("CUDA hybrid FFT plan context/shape/handle changed"))
    end
    _ch_leaf(st.fourier.decision, 4, st.context, st.device)
    _ch_leaf(st.status, 3, st.context, st.device)
    _ch_independent(_ch_owned(st))
    return nothing
end

function _ch_status!(status, stream, label)
    CUDA.synchronize(stream)
    return _ch_check_status(Array(status), label)
end

# The first three words identify the first failed kernel. Some solvers
# append convergence statistics to the same small device transfer.
function _ch_check_status(record, label)
    record[1] == 0 || throw(
        ArgumentError(
            "CUDA hybrid $label rejected category $(record[1]) at index $(record[2]), component $(record[3])",
        ),
    )
    return nothing
end

function _ch_enqueue!(st, label, kernel::F, n::Int, args...) where {F}
    if n > 0
        CUDA.@cuda fastmath = false threads = 256 blocks = cld(n, 256) kernel(st.status, args..., n)
    end
    return nothing
end

function _ch_launch!(st, label, kernel::F, n::Int, args...) where {F}
    n == 0 && return nothing
    fill!(st.status, Int64(0))
    _ch_enqueue!(st, label, kernel, n, args...)
    _ch_status!(st.status, st.stream, label)
    return nothing
end

function _ch_values(st::_ResidentCUDAHybrid, species = st.species)
    for (s, ps) in enumerate(species)
        # init! may admit a changed count; validate every newly loaded leaf before
        # the unchecked device reads use the weight count as their loop bound.
        foreach(a -> _ch_leaf(a, length(ps.weight), st.context, st.device), _ch_particle_leaves(ps))
        _ch_launch!(
            st,
            "population $s",
            _ch_particle_values!,
            length(ps.weight),
            ps.x[1],
            ps.v,
            ps.weight,
            st.g.L[1],
        )
    end
    return nothing
end

function _ch_fields_values(st, f; density = true)
    _ch_launch!(
        st,
        "physical fields",
        _ch_field_values!,
        st.g.n[1],
        _ch_field_arrays(f),
        f.n,
        f.pe,
        f.ninv,
        st.model.nfloor,
        density,
    )
    friction = f.friction
    if friction !== nothing
        _ch_launch!(st, "friction field", _ch_vector_values!, st.g.n[1], friction.field)
        for (s, (part, slip)) in enumerate(zip(friction.parts, friction.slips))
            _ch_launch!(
                st,
                "population $s friction values",
                _ch_vector_values!,
                st.g.n[1],
                (part, slip...),
            )
        end
    end
    minimum(f.B[1]) == maximum(f.B[1]) ||
        throw(ArgumentError("CUDA hybrid Bx must be spatially constant"))
    return nothing
end

function _ch_boundary(st, species = st.species; cyclic = false)
    _ch_storage(st, species)
    _ch_phase(st.initialized, st.primed, st.time, st.step, st.last_dt)
    cyclic || _ch_rk4_clock(st.time, st.step, st.last_dt, st.NB)
    _ch_dissipation_history(st, st.step, st.last_dt, st.last_dissipation)
    _ch_values(st, species)
    _ch_fields_values(st, st.fields)
    return nothing
end
