struct DistributedMixedShockOperators{D,T,C,P,A,S,R,K}
    n::NTuple{D,Int}
    L::NTuple{D,T}
    dx::NTuple{D,T}
    sbp::HybridPlasmaPIC.SBP1D{T}
    ik::K
    gain::NTuple{D,T}
    transverse_count::Int
    comm::C
    plan::P
    physical::A
    spectral::S
    stage::NTuple{3,R}
    temp::R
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

function _mixed_pencil_derivative!(
    out,
    f,
    op::DistributedMixedShockOperators{D,T},
    axis,
) where {D,T}
    context = "Distributed mixed derivative"
    dst, src = parent(out), parent(f)
    if axis == 1
        HybridPlasmaPIC._mpi_collective_stage(op.comm, context, "SBP x") do
            # Physical storage starts with complete x lines. The reshape
            # exposes every owned line to the canonical batched SBP kernel.
            nx = op.n[1]
            HybridPlasmaPIC.sbp_deriv_x!(reshape(dst, nx, :), reshape(src, nx, :), op.sbp)
            HybridPlasmaPIC._mixed_finite(dst, "distributed mixed SBP derivative")
        end
    elseif axis > D || iszero(op.gain[axis])
        fill!(dst, zero(T))
    else
        local_magnitude = maximum(abs, src)
        magnitude = MPI.Allreduce(local_magnitude, MPI.MAX, op.comm)
        safe = SpectralOperators._fft_safe_magnitude(T, op.transverse_count, op.gain[axis])
        scale = SpectralOperators._fft_input_scale(magnitude, safe)
        scaled = _mixed_pencil_defer(nothing) do
            SpectralOperators._copy_fft_input!(parent(op.physical), src, scale)
        end
        mul!(op.spectral, op.plan, op.physical)
        failure = _mixed_pencil_defer(scaled) do
            modes = PencilArrays.global_view(op.spectral)
            SpectralOperators._apply_ik_store!(modes, modes, op.ik[axis-1], axis)
            HybridPlasmaPIC._mixed_finite(parent(op.spectral), "distributed mixed Fourier product")
        end
        ldiv!(op.physical, op.plan, op.spectral)
        HybridPlasmaPIC._mpi_collective_stage(op.comm, context, "Fourier derivative") do
            failure === nothing || throw(failure)
            transformed = parent(op.physical)
            HybridPlasmaPIC._mixed_finite(transformed, "distributed mixed inverse FFT")
            SpectralOperators._store_fft_output!(dst, transformed, scale)
            HybridPlasmaPIC._mixed_finite(dst, "distributed mixed Fourier derivative")
        end
    end
    return out
end

function _mixed_pencil_publish!(out, staging, count)
    for c = 1:count
        copyto!(parent(out[c]), parent(staging[c]))
    end
    return out
end

function _mixed_pencil_curl!(out, v, op)
    for channel in HybridPlasmaPIC._MIXED_CURL_CHANNELS
        _mixed_pencil_curl_component!(out[channel[1]], v, op, channel)
    end
    return out
end

function _mixed_pencil_curl_component!(out, v, op, channel)
    _, plus, plus_axis, minus, minus_axis = channel
    _mixed_pencil_derivative!(out, v[plus], op, plus_axis)
    _mixed_pencil_derivative!(op.temp, v[minus], op, minus_axis)
    HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        "Distributed mixed curl",
        "component subtraction",
    ) do
        a = parent(out)
        a .-= parent(op.temp)
        HybridPlasmaPIC._mixed_finite(a, "distributed mixed curl")
    end
    return out
end

function HybridPlasmaPIC.mixed_gradient!(out, f, op::DistributedMixedShockOperators{D}) where {D}
    HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        "Distributed mixed gradient",
        "input validation",
    ) do
        _require_mixed_components(out, D, "gradient output")
        _mixed_pencil_preflight(op, out, (f,))
    end
    for d = 1:D
        _mixed_pencil_derivative!(op.stage[d], f, op, d)
    end
    return _mixed_pencil_publish!(out, op.stage, D)
end

function HybridPlasmaPIC.mixed_curl!(out, v, op::DistributedMixedShockOperators)
    HybridPlasmaPIC._mpi_collective_stage(op.comm, "Distributed mixed curl", "input validation") do
        _require_mixed_components(out, 3, "curl output")
        _require_mixed_components(v, 3, "curl input")
        _mixed_pencil_preflight(op, out, v)
    end
    _mixed_pencil_curl!(op.stage, v, op)
    return _mixed_pencil_publish!(out, op.stage, 3)
end

function HybridPlasmaPIC.mixed_divergence!(out, v, op::DistributedMixedShockOperators)
    context = "Distributed mixed divergence"
    HybridPlasmaPIC._mpi_collective_stage(op.comm, context, "input validation") do
        _require_mixed_components(v, 3, "divergence input")
        _mixed_pencil_preflight(op, (out,), v)
    end
    _mixed_pencil_divergence!(op.stage[1], v, op)
    copyto!(parent(out), parent(op.stage[1]))
    return out
end

function _mixed_pencil_divergence!(out, v, op::DistributedMixedShockOperators{D}) where {D}
    context = "Distributed mixed divergence"
    _mixed_pencil_derivative!(out, v[1], op, 1)
    staging = parent(out)
    for d = 2:D
        _mixed_pencil_derivative!(op.temp, v[d], op, d)
        HybridPlasmaPIC._mpi_collective_stage(op.comm, context, "component sum") do
            staging .+= parent(op.temp)
            HybridPlasmaPIC._mixed_finite(staging, "distributed mixed divergence")
        end
    end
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
    _mixed_pencil_transpose!(op.stage[1], f, op, d)
    copyto!(parent(out), parent(op.stage[1]))
    return out
end

function _mixed_pencil_transpose!(out, f, op::DistributedMixedShockOperators{D,T}, d) where {D,T}
    context = "Distributed mixed derivative transpose"
    staging = parent(out)
    if d == 1
        weighted, raw = parent(op.temp), parent(f)
        HybridPlasmaPIC._mpi_collective_stage(op.comm, context, "inverse norm") do
            for I in CartesianIndices(raw)
                weighted[I] = (I[1] == 1 || I[1] == op.n[1]) ? T(2) * raw[I] : raw[I]
            end
            HybridPlasmaPIC._mixed_finite(weighted, "distributed mixed transpose inverse norm")
        end
        _mixed_pencil_derivative!(out, op.temp, op, d)
        HybridPlasmaPIC._mpi_collective_stage(op.comm, context, "norm and boundary term") do
            for I in CartesianIndices(staging)
                q = I[1] == 1 || I[1] == op.n[1] ? T(1) / T(2) : one(T)
                boundary = I[1] == 1 ? -one(T) : I[1] == op.n[1] ? one(T) : zero(T)
                staging[I] = -q * staging[I] + boundary / op.dx[1] * weighted[I]
            end
            HybridPlasmaPIC._mixed_finite(staging, "distributed mixed transpose")
        end
    else
        _mixed_pencil_derivative!(out, f, op, d)
        staging .*= -one(T)
    end
    return out
end

struct DistributedMixedHallWorkspace{D,O,R}
    op::O
    pe::R
    ninv::R
    gradp::NTuple{D,R}
    E::NTuple{3,R}
    J::NTuple{3,R}
    zero_lapJ::R
    rate::NTuple{3,R}
    floor_count::Base.RefValue{Int}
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
    lower = zero(Rational{BigInt})
    upper = zero(Rational{BigInt})
    for I in CartesianIndices(Base.tail(axes(Bₗ[1])))
        lo, hi = CartesianIndex((1, Tuple(I)...)), CartesianIndex((op.n[1], Tuple(I)...))
        lower -= exact(Eₗ[2][lo]) * exact(Bₗ[3][lo]) - exact(Eₗ[3][lo]) * exact(Bₗ[2][lo])
        upper += exact(Eₗ[2][hi]) * exact(Bₗ[3][hi]) - exact(Eₗ[3][hi]) * exact(Bₗ[2][hi])
    end
    return (
        volume * HybridPlasmaPIC._mixed_qdot(Bₗ, rateₗ, op),
        volume * HybridPlasmaPIC._mixed_qdot(Jₗ, Eₗ, op),
        area * lower,
        area * upper,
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

function _mixed_pencil_budget(B, E, J, rate, op)
    totals = _pencil_exact_sum(
        op.comm,
        "Distributed mixed magnetic budget",
        "owned magnetic and face work",
        "global work assembly",
        ntuple(_ -> zero(Rational{BigInt}), 4),
        (a, b) -> map(+, a, b),
    ) do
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
    op::DistributedMixedShockOperators{D,T},
    work;
    pressure = nothing,
) where {D,T}
    fields = _mixed_pencil_hall_fields!(out, B, n, ui, physics, op, work; pressure)
    budget = _mixed_pencil_budget(B, fields.E, fields.J, fields.rate, op)
    report = merge(fields, (; budget))
    _mixed_pencil_publish!(out, fields.rate, 3)
    return report
end

function _mixed_pencil_hall_fields!(
    out,
    B,
    n,
    ui,
    physics,
    op::DistributedMixedShockOperators{D,T},
    work;
    pressure,
    extra = (),
) where {D,T}
    fields = _mixed_pencil_hall_electric!(
        B,
        n,
        ui,
        physics,
        op,
        work;
        pressure,
        rate_output = Some(out),
        extra,
    )
    _mixed_pencil_curl!(work.rate, work.E, op)
    HybridPlasmaPIC._faraday_negate!(map(parent, work.rate))
    return merge(fields, (rate = work.rate,))
end

function _mixed_pencil_hall_electric!(
    B,
    n,
    ui,
    physics,
    op::DistributedMixedShockOperators{D,T},
    work;
    pressure,
    rate_output = nothing,
    extra = (),
) where {D,T}
    context = "Distributed mixed Hall stage"
    controls = _agree_configuration(op.comm, context) do
        physics isa HybridPlasmaPIC.HybridModel ||
            throw(ArgumentError("distributed mixed Hall needs a HybridModel"))
        work isa DistributedMixedHallWorkspace && work.op === op || throw(
            ArgumentError("distributed mixed Hall workspace must belong to this operator"),
        )
        for v in (B, ui)
            _require_mixed_components(v, 3, "distributed mixed vector")
        end
        outputs = ()
        if rate_output !== nothing
            outputs = something(rate_output)
            _require_mixed_components(outputs, 3, "distributed mixed rate output")
        end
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
            outputs,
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
    floor, isothermal = controls[1], controls[2]

    HybridPlasmaPIC._mpi_collective_stage(op.comm, context, "pressure and reciprocal density") do
        pe = parent(work.pe)
        density = parent(n)
        if isothermal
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
    for d = 1:D
        _mixed_pencil_derivative!(work.gradp[d], work.pe, op, d)
    end
    _mixed_pencil_curl!(work.J, B, op)
    risk = HybridPlasmaPIC._mpi_collective_stage(op.comm, context, "Ohm field assembly") do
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
    # Only a rate differentiates this field.
    rate_output === nothing || _pencil_require_resolved_ohm(work.E, risk, op.comm, context)
    return (E = work.E, J = work.J, pe = work.pe, gradp = work.gradp, ninv = work.ninv)
end
