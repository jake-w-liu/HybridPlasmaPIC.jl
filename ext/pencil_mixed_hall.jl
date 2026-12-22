mutable struct DistributedMixedShockOperators{D,T,C,P,A,S,R,K}
    const n::NTuple{D,Int}
    const L::NTuple{D,T}
    const dx::NTuple{D,T}
    const sbp::HybridPlasmaPIC.SBP1D{T}
    const ik::K
    const gain::NTuple{D,T}
    const transverse_count::Int
    const comm::C
    const plan::P
    const physical::A
    const spectral::S
    const stage::NTuple{3,R}
    const temp::R
end

function _mixed_pencil_ik(::Type{T}, i, n, L) where {T}
    m = i - 1
    mode = m <= n ÷ 2 ? m : m - n
    k = iseven(n) && m == n ÷ 2 ? zero(T) : T(2π) * mode / L
    return Complex{T}(zero(T), k)
end

"""
    distributed_mixed_shock_operators(n, L; comm=MPI.COMM_WORLD)

Collectively construct D2/D3 SBP-x and transverse Fourier operators on native
CPU pencils. Every physical rank owns complete x lines and a unique transverse
tile. The x transform is the identity. Periodic transverse derivatives use the
odd Fourier symbol with zero even Nyquist. All ranks supply the same geometry
and Float32 or Float64 length tuple. The operator is single-caller; its private
metadata and scratch must not be modified.
"""
function HybridPlasmaPIC.distributed_mixed_shock_operators(n, L; comm = MPI.COMM_WORLD)
    HybridPlasmaPIC.ensure_mpi_initialized!()
    context = "Distributed mixed Hall geometry"
    nn, lengths = _agree_configuration(comm, context) do
        n isa Tuple && length(n) in (2, 3) && all(x -> x isa Integer, n) ||
            throw(ArgumentError("distributed mixed grid requires two or three integer sizes"))
        D = length(n)
        (L isa NTuple{D,Float32} || L isa NTuple{D,Float64}) || throw(
            ArgumentError("distributed mixed lengths must share grid precision and dimension"),
        )
        HybridPlasmaPIC._mixed_mode(eltype(L))
        nn = ntuple(d -> HybridPlasmaPIC._require_positive_intlike("n[$d]", n[d]), D)
        nn[1] >= 3 || throw(ArgumentError("distributed mixed SBP x needs at least three nodes"))
        all(x -> isfinite(x) && x > zero(x), L) ||
            throw(ArgumentError("distributed mixed lengths must be positive and finite"))
        nn, L
    end
    D, T = length(nn), eltype(lengths)
    dims, dx, sbp, ik, gain, transverse_count =
        HybridPlasmaPIC._mpi_collective_stage(comm, context, "geometry preparation") do
            ranks = MPI.Dims_create(MPI.Comm_size(comm), ntuple(_ -> Cint(0), D - 1))
            dims = ntuple(i -> Int(ranks[i]), D - 1)
            # Each topology dimension moves one position left in a transverse
            # transpose, with unchanged global extents for these transforms.
            all(i -> dims[i] <= min(nn[i], nn[i+1]), eachindex(dims)) ||
                throw(ArgumentError("the process grid would have an empty mixed pencil"))
            HybridPlasmaPIC._mixed_count(nn)
            sbp = HybridPlasmaPIC.SBP1D(nn[1], lengths[1])
            dx = ntuple(d -> d == 1 ? sbp.dx : lengths[d] / nn[d], D)
            all(h -> isfinite(h) && h > zero(T), dx) ||
                throw(ArgumentError("distributed mixed spacings must be positive and finite"))
            dx[1] / T(2) >= floatmin(T) && isfinite(T(2) * dx[1]) && isfinite(one(T) / dx[1]) ||
                throw(ArgumentError("invalid distributed mixed SBP coefficients"))
            ik = ntuple(D - 1) do i
                d = i + 1
                values = [_mixed_pencil_ik(T, j, nn[d], lengths[d]) for j = 1:nn[d]]
                all(isfinite, values) || throw(
                    ArgumentError("distributed mixed Fourier coefficients must be finite"),
                )
                values
            end
            gain = (zero(T), map(a -> maximum(abs, a), ik)...)
            dims, dx, sbp, ik, gain, HybridPlasmaPIC._mixed_count(Base.tail(nn))
        end
    topology = PencilArrays.MPITopology(comm, dims)
    return HybridPlasmaPIC._mpi_collective_stage(comm, context, "workspace allocation") do
        pencil = PencilArrays.Pencil(topology, nn)
        transforms = (
            PencilFFTs.Transforms.NoTransform(),
            ntuple(_ -> PencilFFTs.Transforms.FFT(), D - 1)...,
        )
        plan = PencilFFTs.PencilFFTPlan(pencil, transforms, T)
        physical = PencilFFTs.allocate_input(plan)
        spectral = PencilFFTs.allocate_output(plan)
        owner = PencilArrays.pencil(physical)
        ranges = PencilArrays.range_local(owner, PencilArrays.LogicalOrder())
        ranges[1] == 1:nn[1] &&
            all(r -> !isempty(r), ranges) &&
            PencilArrays.permutation(owner) isa PencilArrays.NoPermutation || throw(
            ArgumentError(
                "distributed mixed physical pencils must own full x lines in natural order",
            ),
        )
        stage = ntuple(_ -> similar(physical, T), 3)
        DistributedMixedShockOperators(
            nn,
            lengths,
            dx,
            sbp,
            ik,
            gain,
            transverse_count,
            comm,
            plan,
            physical,
            spectral,
            stage,
            similar(physical, T),
        )
    end
end

function HybridPlasmaPIC.distributed_field(op::DistributedMixedShockOperators)
    return fill!(similar(op.stage[1]), zero(eltype(op.stage[1])))
end

function _mixed_pencil_storage(op::DistributedMixedShockOperators{D,T}) where {D,T}
    HybridPlasmaPIC._mixed_mode(T)
    H, dx = op.sbp.H, op.dx[1]
    length(H) == op.n[1] || throw(DimensionMismatch("distributed mixed SBP norm length changed"))
    for i in eachindex(H)
        H[i] == (i == 1 || i == op.n[1] ? dx / T(2) : dx) ||
            throw(ArgumentError("distributed mixed SBP norm changed"))
    end
    for d = 2:D
        modes = op.ik[d-1]
        length(modes) == op.n[d] ||
            throw(DimensionMismatch("distributed mixed Fourier coefficient count changed"))
        for i in eachindex(modes)
            modes[i] == _mixed_pencil_ik(T, i, op.n[d], op.L[d]) ||
                throw(ArgumentError("distributed mixed Fourier coefficients changed"))
        end
    end
    return nothing
end

function _require_mixed_pencil(a, op::DistributedMixedShockOperators{D,T}, name) where {D,T}
    a isa PencilArrays.PencilArray{T,D} && parent(a) isa Array{T,D} ||
        throw(ArgumentError("$name must be a $D-dimensional CPU PencilArray{$T}"))
    PencilArrays.pencil(a) === PencilArrays.pencil(op.physical) ||
        throw(ArgumentError("$name must use this operator's physical pencil"))
    axes(parent(a)) == axes(parent(op.stage[1])) ||
        throw(DimensionMismatch("$name does not match the owned physical cells"))
    return nothing
end

function _require_mixed_components(v, count, name)
    v isa Tuple && length(v) == count ||
        throw(ArgumentError("$name must be a tuple of $count rank-owned fields"))
    return nothing
end

function _mixed_pencil_preflight(op, outputs, inputs; extra = (), private_storage = ())
    _mixed_pencil_storage(op)
    for a in (outputs..., inputs..., extra...)
        _require_mixed_pencil(a, op, "distributed mixed operand")
    end
    HybridPlasmaPIC._mixed_noalias(
        (
            map(
                parent,
                (outputs..., inputs..., extra..., op.stage..., op.temp, op.physical, op.spectral),
            )...,
            op.sbp.H,
            op.ik...,
            private_storage...,
        ),
        "distributed mixed call",
    )
    for a in inputs
        HybridPlasmaPIC._mixed_finite(parent(a), "distributed mixed input")
    end
    return nothing
end

# Local work between two communications. A failure waits for the next agreement, so the
# remaining communications still match on every rank. Fatal failures are excluded.
function _mixed_pencil_defer(f, failure)
    failure === nothing || return failure
    try
        f()
        return nothing
    catch err
        (err isa InterruptException || err isa OutOfMemoryError || err isa StackOverflowError) &&
            rethrow()
        return err
    end
end

# The same with the value of the work, or a fallback after a failure.
function _mixed_pencil_attempt(f, failure, fallback)
    result = Ref(fallback)
    failed = _mixed_pencil_defer(failure) do
        result[] = f()
    end
    return result[], failed
end

# Throw a deferred failure at the same point on every rank.
function _mixed_pencil_settle(failure, op, context, phase)
    HybridPlasmaPIC._mpi_collective_stage(op.comm, context, phase) do
        failure === nothing || throw(failure)
    end
    return nothing
end

_mixed_pencil_magnitude(a) = maximum(abs, parent(a))

# Largest values over all ranks. A rank with a deferred failure or a NaN sends infinities,
# and every rank then stops here. A finite result means that no failure is pending.
function _mixed_pencil_reduce(failure, values::NTuple{N,T}, op, context, phase) where {N,T}
    buffer = T[failure === nothing && !isnan(x) ? x : T(Inf) for x in values]
    MPI.Allreduce!(buffer, MPI.MAX, op.comm)
    if !all(isfinite, buffer)
        _mixed_pencil_settle(failure, op, context, phase)
        throw(ArgumentError("$context $phase crosses its finite range"))
    end
    return ntuple(i -> buffer[i], Val(N))
end

# Transverse derivatives that share one complex transform, as (sign, a, b). The transform
# of u + iv is multiplied by sign*k[a] + i*k[b], with k the signed wavenumbers of an axis.
# The real and imaginary parts of the inverse are the two results.
const _MIXED_PAIRED_CURL = (1, 3, 2)   # ∂y u + ∂z v and ∂y v - ∂z u
const _MIXED_NORMAL_CURL = (1, 2, 3)   # ∂z u and -∂y u, without v
const _MIXED_GRADIENT = (-1, 3, 2)     # ∂y u and ∂z u, without v

_mixed_pencil_gain(op::DistributedMixedShockOperators{D,T}, axis) where {D,T} =
    axis > D ? zero(T) : op.gain[axis]

@inline _mixed_pencil_wave(op::DistributedMixedShockOperators{D,T}, axis, I) where {D,T} =
    axis > D ? zero(T) : imag(op.ik[axis-1][I[axis]])

function _mixed_pencil_pack!(dst, u, v, scale)
    v === nothing && return SpectralOperators._copy_fft_input!(dst, parent(u), scale)
    a, b = parent(u), parent(v)
    if isone(scale)
        dst .= complex.(a, b)
        return dst
    end
    for i in eachindex(dst, a, b)
        x, y = a[i] / scale, b[i] / scale
        iszero(x) == iszero(a[i]) && iszero(y) == iszero(b[i]) ||
            throw(ArgumentError("spectral input dynamic range is too wide for lossless rescaling"))
        dst[i] = Complex(x, y)
    end
    return dst
end

function _mixed_pencil_apply_waves!(modes, op, (sign, a, b))
    @inbounds for I in CartesianIndices(modes)
        modes[I] *= Complex(sign * _mixed_pencil_wave(op, a, I), _mixed_pencil_wave(op, b, I))
    end
    return modes
end

_mixed_pencil_unpack!(::Nothing, part, transformed, scale) = nothing
function _mixed_pencil_unpack!(out, part::F, transformed, scale) where {F}
    dst, src = parent(out), parent(transformed)
    for i in eachindex(dst, src)
        dst[i] = part(src[i]) * scale
    end
    return nothing
end

# Both results of one entry above, for fields no larger than `magnitude` on any rank. Either
# output may be `nothing`. The caller checks the final values for overflow.
function _mixed_pencil_transverse!(
    failure,
    (first_out, second_out),
    (u, v),
    op::DistributedMixedShockOperators{D,T},
    (sign, a, b),
    magnitude::T,
) where {D,T}
    clear!(out) = out === nothing ? nothing : fill!(parent(out), zero(T))
    first_gain = _mixed_pencil_gain(op, b)
    second_gain = iszero(sign) ? zero(T) : _mixed_pencil_gain(op, a)
    gain = first_gain + second_gain
    if iszero(magnitude) || iszero(gain)
        clear!(first_out)
        clear!(second_out)
        return failure
    end
    safe = SpectralOperators._fft_safe_magnitude(T, op.transverse_count, gain)
    scale = SpectralOperators._fft_input_scale(magnitude, safe)
    packed = _mixed_pencil_defer(failure) do
        _mixed_pencil_pack!(parent(op.physical), u, v, scale)
    end
    mul!(op.spectral, op.plan, op.physical)
    _mixed_pencil_apply_waves!(PencilArrays.global_view(op.spectral), op, (sign, a, b))
    ldiv!(op.physical, op.plan, op.spectral)
    _mixed_pencil_unpack!(first_out, real, op.physical, scale)
    _mixed_pencil_unpack!(second_out, imag, op.physical, scale)
    # One field gives one derivative per part. It is exactly zero on an axis without modes.
    v === nothing && iszero(first_gain) && clear!(first_out)
    v === nothing && iszero(second_gain) && clear!(second_out)
    return packed
end

# SBP derivative along x. Every rank owns complete x lines.
function _mixed_pencil_normal!(out, f, op)
    nx = op.n[1]
    HybridPlasmaPIC.sbp_deriv_x!(reshape(parent(out), nx, :), reshape(parent(f), nx, :), op.sbp)
    return parent(out)
end

function _mixed_pencil_publish!(out, staging, count)
    for c = 1:count
        copyto!(parent(out[c]), parent(staging[c]))
    end
    return out
end

function _mixed_pencil_gradient!(
    failure,
    out,
    f,
    op::DistributedMixedShockOperators{D},
    magnitude,
) where {D}
    outputs = (out[2], D == 3 ? out[D] : nothing)
    transformed =
        _mixed_pencil_transverse!(failure, outputs, (f, nothing), op, _MIXED_GRADIENT, magnitude)
    return _mixed_pencil_defer(transformed) do
        _mixed_pencil_normal!(out[1], f, op)
        for d = 1:D
            HybridPlasmaPIC._mixed_finite(parent(out[d]), "distributed mixed gradient")
        end
    end
end

# Curl of `v`, and its divergence on request from the same transforms.
function _mixed_pencil_curl!(failure, out, v, op, magnitudes, divergence = nothing)
    paired = _mixed_pencil_transverse!(
        failure,
        (divergence, out[1]),
        (v[2], v[3]),
        op,
        _MIXED_PAIRED_CURL,
        max(magnitudes[2], magnitudes[3]),
    )
    transformed = _mixed_pencil_transverse!(
        paired,
        (out[2], out[3]),
        (v[1], nothing),
        op,
        _MIXED_NORMAL_CURL,
        magnitudes[1],
    )
    return _mixed_pencil_defer(transformed) do
        parent(out[2]) .-= _mixed_pencil_normal!(op.temp, v[3], op)
        parent(out[3]) .+= _mixed_pencil_normal!(op.temp, v[2], op)
        for c = 1:3
            HybridPlasmaPIC._mixed_finite(parent(out[c]), "distributed mixed curl")
        end
        divergence === nothing || _mixed_pencil_add_normal!(divergence, v[1], op)
    end
end

function _mixed_pencil_add_normal!(divergence, normal, op)
    parent(divergence) .+= _mixed_pencil_normal!(op.temp, normal, op)
    HybridPlasmaPIC._mixed_finite(parent(divergence), "distributed mixed divergence")
    return nothing
end

# `magnitude` bounds the transverse components.
function _mixed_pencil_divergence!(
    failure,
    out,
    v,
    op::DistributedMixedShockOperators{D},
    magnitude,
) where {D}
    fields = (v[2], D == 3 ? v[D] : nothing)
    transformed = _mixed_pencil_transverse!(
        failure,
        (out, nothing),
        fields,
        op,
        _MIXED_PAIRED_CURL,
        magnitude,
    )
    return _mixed_pencil_defer(transformed) do
        _mixed_pencil_add_normal!(out, v[1], op)
    end
end

function HybridPlasmaPIC.mixed_gradient!(out, f, op::DistributedMixedShockOperators{D}) where {D}
    context = "Distributed mixed gradient"
    HybridPlasmaPIC._mpi_collective_stage(op.comm, context, "input validation") do
        _require_mixed_components(out, D, "gradient output")
        _mixed_pencil_preflight(op, out, (f,))
    end
    (magnitude,) =
        _mixed_pencil_reduce(nothing, (_mixed_pencil_magnitude(f),), op, context, "input")
    failure = _mixed_pencil_gradient!(nothing, op.stage, f, op, magnitude)
    _mixed_pencil_settle(failure, op, context, "derivatives")
    return _mixed_pencil_publish!(out, op.stage, D)
end

function HybridPlasmaPIC.mixed_curl!(out, v, op::DistributedMixedShockOperators)
    context = "Distributed mixed curl"
    HybridPlasmaPIC._mpi_collective_stage(op.comm, context, "input validation") do
        _require_mixed_components(out, 3, "curl output")
        _require_mixed_components(v, 3, "curl input")
        _mixed_pencil_preflight(op, out, v)
    end
    magnitudes =
        _mixed_pencil_reduce(nothing, map(_mixed_pencil_magnitude, v), op, context, "input")
    failure = _mixed_pencil_curl!(nothing, op.stage, v, op, magnitudes)
    _mixed_pencil_settle(failure, op, context, "derivatives")
    return _mixed_pencil_publish!(out, op.stage, 3)
end

function HybridPlasmaPIC.mixed_divergence!(out, v, op::DistributedMixedShockOperators)
    context = "Distributed mixed divergence"
    HybridPlasmaPIC._mpi_collective_stage(op.comm, context, "input validation") do
        _require_mixed_components(v, 3, "divergence input")
        _mixed_pencil_preflight(op, (out,), v)
    end
    transverse = map(_mixed_pencil_magnitude, Base.tail(v))
    magnitudes = _mixed_pencil_reduce(nothing, transverse, op, context, "input")
    failure = _mixed_pencil_divergence!(nothing, op.stage[1], v, op, max(magnitudes...))
    _mixed_pencil_settle(failure, op, context, "derivatives")
    copyto!(parent(out), parent(op.stage[1]))
    return out
end

function HybridPlasmaPIC.mixed_derivative_transpose!(
    out,
    f,
    op::DistributedMixedShockOperators{D,T},
    axis,
) where {D,T}
    context = "Distributed mixed derivative transpose"
    (d,) = _agree_configuration(op.comm, context) do
        axis isa Integer && 1 <= axis <= D ||
            throw(ArgumentError("distributed mixed transpose axis must be between 1 and $D"))
        _mixed_pencil_preflight(op, (out,), (f,))
        (Int(axis),)
    end
    failure = if d == 1
        _mixed_pencil_defer(() -> _mixed_pencil_normal_transpose!(op.stage[1], f, op), nothing)
    else
        (magnitude,) =
            _mixed_pencil_reduce(nothing, (_mixed_pencil_magnitude(f),), op, context, "input")
        _mixed_pencil_transverse!(
            nothing,
            (op.stage[1], nothing),
            (f, nothing),
            op,
            (0, d, d),
            magnitude,
        )
    end
    staging = parent(op.stage[1])
    checked = _mixed_pencil_defer(failure) do
        d == 1 || (staging .*= -one(T))
        HybridPlasmaPIC._mixed_finite(staging, "distributed mixed transpose")
    end
    _mixed_pencil_settle(checked, op, context, "derivative")
    copyto!(parent(out), staging)
    return out
end

function _mixed_pencil_normal_transpose!(
    out,
    f,
    op::DistributedMixedShockOperators{D,T},
) where {D,T}
    staging, weighted, raw = parent(out), parent(op.temp), parent(f)
    for I in CartesianIndices(raw)
        weighted[I] = (I[1] == 1 || I[1] == op.n[1]) ? T(2) * raw[I] : raw[I]
    end
    HybridPlasmaPIC._mixed_finite(weighted, "distributed mixed transpose inverse norm")
    _mixed_pencil_normal!(out, op.temp, op)
    for I in CartesianIndices(staging)
        q = I[1] == 1 || I[1] == op.n[1] ? T(1) / T(2) : one(T)
        boundary = I[1] == 1 ? -one(T) : I[1] == op.n[1] ? one(T) : zero(T)
        staging[I] = -q * staging[I] + boundary / op.dx[1] * weighted[I]
    end
    return nothing
end

const _MIXED_PENCIL_STAGE = "Distributed mixed Hall stage"

mutable struct DistributedMixedHallWorkspace{D,O,R}
    const op::O
    const pe::R
    const ninv::R
    const gradp::NTuple{D,R}
    const E::NTuple{3,R}
    const J::NTuple{3,R}
    const zero_lapJ::R
    const rate::NTuple{3,R}
    const floor_count::Base.RefValue{Int}
end

"""
    distributed_mixed_hall_workspace(op)

Allocate rank-local, single-caller Hall scratch tied to the exact distributed
operator. Allocation itself is local. Fields returned by a Hall stage borrow
this storage until the next use.
"""
function HybridPlasmaPIC.distributed_mixed_hall_workspace(
    op::DistributedMixedShockOperators{D},
) where {D}
    A() = HybridPlasmaPIC.distributed_field(op)
    V() = ntuple(_ -> A(), 3)
    return DistributedMixedHallWorkspace(
        op,
        A(),
        A(),
        ntuple(_ -> A(), D),
        V(),
        V(),
        A(),
        V(),
        Ref(0),
    )
end

_mixed_pencil_hall_arrays(work) =
    (work.pe, work.ninv, work.gradp..., work.E..., work.J..., work.zero_lapJ, work.rate...)

function _mixed_pencil_owned_budget(B, E, J, rate, op)
    exact = HybridPlasmaPIC._exact_rational
    Bₗ, Eₗ, Jₗ, rateₗ = map(parent, B), map(parent, E), map(parent, J), map(parent, rate)
    volume = prod(map(exact, op.dx))
    area = prod(map(exact, Base.tail(op.dx)))
    lower, upper = HybridPlasmaPIC._ExactProductSum(), HybridPlasmaPIC._ExactProductSum()
    for I in CartesianIndices(Base.tail(axes(Bₗ[1])))
        low, high = CartesianIndex((1, Tuple(I)...)), CartesianIndex((op.n[1], Tuple(I)...))
        HybridPlasmaPIC._add_poynting!(lower, Eₗ, Bₗ, low, -1)
        HybridPlasmaPIC._add_poynting!(upper, Eₗ, Bₗ, high, 1)
    end
    return (
        volume * HybridPlasmaPIC._mixed_qdot(Bₗ, rateₗ, op),
        volume * HybridPlasmaPIC._mixed_qdot(Jₗ, Eₗ, op),
        area * exact(lower),
        area * exact(upper),
    )
end

function _mixed_pencil_budget_report(power, work, lower, upper)
    outward = lower + upper
    return (
        magnetic_power = power,
        current_work = work,
        outward_poynting = outward,
        identity_residual = power + work + outward,
        outward_poynting_low = lower,
        outward_poynting_high = upper,
    )
end

function _mixed_pencil_budget(B, E, J, rate, op, failure = nothing)
    totals = _pencil_exact_sum(
        op.comm,
        "Distributed mixed magnetic budget",
        "owned magnetic and face work",
        "global work assembly",
        ntuple(_ -> zero(Rational{BigInt}), 4),
        (a, b) -> map(+, a, b),
    ) do
        failure === nothing || throw(failure)
        _mixed_pencil_owned_budget(B, E, J, rate, op)
    end
    return _mixed_pencil_budget_report(totals...)
end

function HybridPlasmaPIC.mixed_magnetic_rate_budget(
    B,
    E,
    J,
    rate,
    op::DistributedMixedShockOperators,
)
    HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        "Distributed mixed magnetic budget",
        "input validation",
    ) do
        for v in (B, E, J, rate)
            _require_mixed_components(v, 3, "magnetic budget input")
        end
        _mixed_pencil_preflight(op, (), (B..., E..., J..., rate...))
    end
    return _mixed_pencil_budget(B, E, J, rate, op)
end

"""
    mixed_hall_rhs!(out, B, n, ui, physics, op::DistributedMixedShockOperators, work; pressure=nothing)

Collectively form the raw ideal Hall induction rate from the owned pencils and
return borrowed derived fields with a communicator-wide exact stored-field
magnetic work ledger. Supply strictly positive stage pressure for evolving
electrons. Isothermal pressure is derived from density. This is a field
operator. Calling it does not apply SAT, projection, or a time step.
"""
function HybridPlasmaPIC.mixed_hall_rhs!(
    out,
    B,
    n,
    ui,
    physics,
    op::DistributedMixedShockOperators,
    work;
    pressure = nothing,
)
    floor = _mixed_pencil_hall_preflight(out, B, n, ui, physics, op, work, pressure)
    fields, _, failure =
        _mixed_pencil_hall_rate!(nothing, B, n, ui, physics, op, work, pressure, floor)
    budget = _mixed_pencil_budget(B, fields.E, fields.J, fields.rate, op, failure)
    report = merge(fields, (; budget))
    _mixed_pencil_publish!(out, fields.rate, 3)
    return report
end

# Admit the operands of one Hall stage on every rank and return the density floor.
# Without a rate output, `outputs` is `nothing`.
function _mixed_pencil_hall_preflight(
    outputs,
    B,
    n,
    ui,
    physics,
    op::DistributedMixedShockOperators{D,T},
    work,
    pressure,
    extra = (),
) where {D,T}
    controls = _agree_configuration(op.comm, _MIXED_PENCIL_STAGE) do
        physics isa HybridPlasmaPIC.HybridModel ||
            throw(ArgumentError("distributed mixed Hall needs a HybridModel"))
        work isa DistributedMixedHallWorkspace && work.op === op || throw(
            ArgumentError("distributed mixed Hall workspace must belong to this operator"),
        )
        for v in (B, ui)
            _require_mixed_components(v, 3, "distributed mixed vector")
        end
        outputs === nothing ||
            _require_mixed_components(outputs, 3, "distributed mixed rate output")
        all(HybridPlasmaPIC._particle_stored_zero, (physics.η, physics.ηH, physics.de2)) ||
            throw(ArgumentError("distributed mixed Hall requires original η=ηH=de2=0"))
        floor = HybridPlasmaPIC._require_finite_positive_real("nfloor", physics.nfloor, T)
        closure = physics.closure
        if pressure === nothing
            closure isa HybridPlasmaPIC.IsothermalElectrons{T} || throw(
                ArgumentError(
                    "distributed mixed Hall requires grid-precision isothermal electrons or stored evolving pressure",
                ),
            )
            control = HybridPlasmaPIC._require_finite_nonnegative_real("Te", closure.Te, T)
            inputs = (B..., n, ui...)
        else
            closure isa HybridPlasmaPIC.EvolvingElectrons{T} || throw(
                ArgumentError(
                    "distributed mixed Hall stored pressure requires grid-precision EvolvingElectrons",
                ),
            )
            control = closure.γ
            inputs = (B..., n, ui..., pressure)
        end
        _mixed_pencil_preflight(
            op,
            something(outputs, ()),
            inputs;
            extra = (_mixed_pencil_hall_arrays(work)..., extra...),
        )
        all(x -> x >= floor, parent(n)) ||
            throw(ArgumentError("distributed mixed Hall density must be at least nfloor"))
        pressure === nothing ||
            all(>(zero(T)), parent(pressure)) ||
            throw(ArgumentError("distributed mixed Hall stored pressure must be strictly positive"))
        floor, pressure === nothing, control, length(extra)
    end
    return controls[1]
end

# Pressure gradient, current and electric field of an admitted stage. Return the largest
# magnetic value, whether a product lost precision near zero, and a deferred failure.
# A `divergence` array receives the divergence of B from the transforms of its curl.
function _mixed_pencil_ohm!(
    failure,
    B,
    n,
    ui,
    physics,
    op::DistributedMixedShockOperators{D,T},
    work,
    pressure,
    floor,
    divergence = nothing,
) where {D,T}
    prepared = _mixed_pencil_defer(failure) do
        pe = parent(work.pe)
        density = parent(n)
        if pressure === nothing
            HybridPlasmaPIC.electron_pressure!(pe, density, physics.closure)
        else
            copyto!(pe, parent(pressure))
        end
        HybridPlasmaPIC._mixed_finite(pe, "distributed mixed Hall pressure")
        reciprocal = parent(work.ninv)
        HybridPlasmaPIC._ohm_ninv!(reciprocal, density, floor, work.floor_count)
        iszero(work.floor_count[]) ||
            throw(ArgumentError("distributed mixed Hall density clipping is unsupported"))
        HybridPlasmaPIC._mixed_finite(reciprocal, "distributed mixed Hall reciprocal density")
    end
    sizes = _mixed_pencil_reduce(
        prepared,
        map(_mixed_pencil_magnitude, (B..., work.pe)),
        op,
        _MIXED_PENCIL_STAGE,
        "pressure and reciprocal density",
    )
    gradient = _mixed_pencil_gradient!(nothing, work.gradp, work.pe, op, sizes[4])
    current = _mixed_pencil_curl!(gradient, work.J, B, op, Base.front(sizes), divergence)
    risk, assembled = _mixed_pencil_attempt(current, false) do
        E = map(parent, work.E)
        # All three inactive hyperresistive rows read the same exact zero.
        lapJ = fill!(parent(work.zero_lapJ), zero(T))
        inexact = HybridPlasmaPIC._ohm_field_rows!(
            E,
            map(parent, ui),
            map(parent, B),
            map(parent, work.J),
            (lapJ, lapJ, lapJ),
            map(parent, work.gradp),
            parent(work.ninv),
            zero(T),
            zero(T),
        )
        foreach(a -> HybridPlasmaPIC._mixed_finite(a, "distributed mixed Hall electric field"), E)
        inexact
    end
    return max(sizes[1], sizes[2], sizes[3]), risk, assembled
end

_mixed_pencil_stage_fields(work) =
    (E = work.E, J = work.J, pe = work.pe, gradp = work.gradp, ninv = work.ninv)

# Electric field alone, for particle kicks and stored output.
function _mixed_pencil_hall_electric!(B, n, ui, physics, op, work; pressure)
    floor = _mixed_pencil_hall_preflight(nothing, B, n, ui, physics, op, work, pressure)
    _, _, failure = _mixed_pencil_ohm!(nothing, B, n, ui, physics, op, work, pressure, floor)
    _mixed_pencil_settle(failure, op, _MIXED_PENCIL_STAGE, "Ohm field assembly")
    return _mixed_pencil_stage_fields(work)
end

# Faraday rate of an admitted stage with a deferred failure. With a `divergence` array also
# return the largest constraint rows of B and the size of B, from the same derivatives.
function _mixed_pencil_hall_rate!(
    failure,
    B,
    n,
    ui,
    physics,
    op::DistributedMixedShockOperators{D,T},
    work,
    pressure,
    floor,
    divergence = nothing,
) where {D,T}
    source, risk, assembled =
        _mixed_pencil_ohm!(failure, B, n, ui, physics, op, work, pressure, floor, divergence)
    rows =
        divergence === nothing ? ntuple(_ -> zero(T), 3) :
        _mixed_pencil_constraint_maxima(B[1], divergence, work.J[1], op)
    context = _MIXED_PENCIL_STAGE
    largest = _mixed_pencil_reduce(
        assembled,
        (map(_mixed_pencil_magnitude, work.E)..., T(risk), rows...),
        op,
        context,
        "Ohm field assembly",
    )
    electric = ntuple(c -> largest[c], Val(3))
    # A lost product matters only if the whole field is that small.
    iszero(largest[4]) ||
        max(electric...) >= floatmin(T) ||
        throw(ArgumentError("$context Ohm field underflows as a whole"))
    rotated = _mixed_pencil_curl!(nothing, work.rate, work.E, op, electric)
    advanced = _mixed_pencil_defer(rotated) do
        HybridPlasmaPIC._faraday_negate!(map(parent, work.rate))
    end
    state = (rows = ntuple(i -> largest[4+i], Val(3)), source = source)
    return merge(_mixed_pencil_stage_fields(work), (rate = work.rate,)), state, advanced
end
