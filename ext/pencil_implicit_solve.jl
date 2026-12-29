# Each Krylov vector stores just the opening-owner velocity rows and six
# physical pencils. Projection uses the global extrema of each axial plane.
HPIC._implicit_pic_all(st::DistributedImplicitEMPIC, ok) =
    MPI.Allreduce(Int(ok), min, st.g.fft.comm) == 1
HPIC._implicit_pic_any(st::DistributedImplicitEMPIC, changed) =
    MPI.Allreduce(Int(changed), max, st.g.fft.comm) == 1
HPIC._implicit_pic_max(st::DistributedImplicitEMPIC, value) =
    MPI.Allreduce(value, max, st.g.fft.comm)
# These maxima are independent and always consumed together.
function _implicit_pencil_maxima(st, values::NTuple{3,T}) where {T}
    buffer = T[values...]
    MPI.Allreduce!(buffer, MPI.MAX, st.g.fft.comm)
    return (buffer[1], buffer[2], buffer[3])
end

HPIC._implicit_pic_max(st::DistributedImplicitEMPIC, values::NTuple{3,T}) where {T} =
    _implicit_pencil_maxima(st, values)

# Combine these local classifications with MAX. A zero vector on all
# ranks needs no exchange. Otherwise each derivative line must be flat
# on every rank before a check at the seams is worthwhile.
function _implicit_projection_class(fields, sourceless)
    sourceless || return 1
    all(a -> all(iszero, a), fields) && return -1
    return HPIC._implicit_em_flat_vector(fields, 3) ? 0 : 1
end

function _implicit_identity_projection(st, fields, classification)
    iszero(classification) || return classification < 0
    # Only one value per local line is necessary after proving local
    # constancy. Curls are computed later and their scratch is free even
    # while the Newton probe and its residual are both live.
    pencil = PencilArrays.pencil(st.g.physical)
    topology = PencilArrays.topology(pencil)
    samples = st.work.curlE[1]
    valid = true
    for (p, d) in enumerate(PencilArrays.decomposition(pencil))
        size(topology)[p] == 1 && continue
        field = fields[d]
        lines = CartesianIndices(Base.setindex(size(field), 1, d))
        comm = topology.subcomms[p]
        if MPI.Comm_rank(comm) == 0
            for (i, I) in enumerate(lines)
                samples[i] = field[I]
            end
        end
        for first = 1:Int(typemax(Cint)):length(lines)
            last = min(length(lines), first + Int(typemax(Cint)) - 1)
            MPI.Bcast!(view(samples, first:last), 0, comm)
        end
        for (i, I) in enumerate(lines)
            valid &= samples[i] == field[I]
        end
    end
    return HPIC._implicit_pic_all(st, valid)
end

# The current, electric and magnetic projections retain the same zero
# modes as the serial solve. Combine their sums in one reduction.
function _implicit_pencil_projection(st, fields, densities = nothing; overflow = 0, legacy = false)
    z = zero(Rational{BigInt})
    owned = st._layout.by_rank[st._layout.rank]
    bounds = HPIC._implicit_em_planes(fields, st.g.n, owned)
    # The same collective selects one scale for the density difference
    # even when the increment is confined to a single pencil.
    if densities !== nothing
        before, after = densities
        # The two private deposits have finished their exchanges. Reject
        # on every pencil before reading a partial source into the solve.
        change = _pencil_density_change(before, after)
        push!(
            bounds,
            _implicit_projection_class(fields[1:3], iszero(change)),
            _implicit_projection_class(fields[4:6], all(iszero, after)),
            _implicit_projection_class(fields[7:9], true),
            overflow,
            change,
        )
    end
    MPI.Allreduce!(bounds, MPI.MAX, st.g.fft.comm)
    if densities !== nothing && !iszero(bounds[end-1])
        reason = bounds[end-1] == 2 ? :charge_range : :current_range
        throw(HPIC._ImplicitEMTrialError(reason))
    end
    dc = _pencil_exact_sum(
        st.g.fft.comm,
        _PENCIL_IMPLICIT_CONTEXT,
        "local zero modes",
        "projection zero modes",
        map(_ -> z, fields),
        (a, b) -> map(+, a, b),
    ) do
        HPIC._implicit_em_dc(fields)
    end
    projection = HPIC._implicit_em_projection(dc, bounds, st.g.n, owned)
    densities === nothing && return projection
    legacy && return projection, last(bounds), (false, false, false)
    identity = (
        _implicit_identity_projection(st, fields[1:3], bounds[end-4]),
        _implicit_identity_projection(st, fields[4:6], bounds[end-3]),
        _implicit_identity_projection(st, fields[7:9], bounds[end-2]),
    )
    return projection, last(bounds), identity
end

function HPIC._gmres_norm(A::HPIC._ImplicitHybridJacobian{<:DistributedImplicitEMPIC}, x)
    comm = A.state.g.fft.comm
    n = HPIC.BLAS.nrm2(x)
    # Avoid squaring an unscaled norm. An invalid rank must poison the same
    # norm everywhere, even for MPI implementations that ignore NaNs in max.
    largest = MPI.Allreduce(isfinite(n) ? n : oftype(n, Inf), max, comm)
    (iszero(largest) || !isfinite(largest)) && return largest
    return largest * sqrt(MPI.Allreduce((n / largest)^2, +, comm))
end
function HPIC._gmres_dot(A::HPIC._ImplicitHybridJacobian{<:DistributedImplicitEMPIC}, x, y)
    return MPI.Allreduce(HPIC.BLAS.dot(x, y), +, A.state.g.fft.comm)
end

function HPIC._implicit_em_magnetic_buffers(st::DistributedImplicitEMPIC)
    g = st.g
    return HPIC._mpi_collective_stage(g.fft.comm, _PENCIL_IMPLICIT_CONTEXT, "vacuum spectra") do
        ntuple(_ -> HPIC.distributed_fft_output(g.fft), 3)
    end
end

# Local constancy need not extend across a pencil seam. For a candidate
# gradient (axis zero) compare the transverse planes of each component.
# For a wave along a single axis, compare all six fields on those planes.
# Each rank contributes one sample per local plane and component.
function _implicit_plane_agreement(st, src::Vector{T}, axis) where {T}
    g = st.g
    n = size(parent(g.physical))
    bounds = HPIC._mpi_collective_stage(g.fft.comm, _PENCIL_IMPLICIT_CONTEXT, "axial planes") do
        owned = st._layout.by_rank[st._layout.rank]
        cells = prod(n)
        result = fill(T(-Inf), iszero(axis) ? 4 * sum(g.n) : 12 * g.n[axis])
        offset = 0
        for c = 1:6
            d = iszero(axis) ? mod1(c, 3) : axis
            stride = d == 1 ? 1 : d == 2 ? n[1] : n[1] * n[2]
            base = length(src) - (7 - c) * cells
            for (i, j) in enumerate(owned[d])
                x = src[base+1+(i-1)*stride]
                result[offset+j] = x
                result[offset+g.n[d]+j] = -x
            end
            offset += 2 * g.n[d]
        end
        result
    end
    MPI.Allreduce!(bounds, MPI.MAX, g.fft.comm)
    offset = 0
    for c = 1:6
        width = g.n[iszero(axis) ? mod1(c, 3) : axis]
        for i = 1:width
            bounds[offset+i] == -bounds[offset+width+i] || return nothing
        end
        offset += 2width
    end
    return bounds
end

function _implicit_pencil_vacuum_axes(st, src)
    gradient, axis = HPIC._implicit_em_vacuum_axes(src, size(parent(st.g.physical)))
    # A locally constant input permits all three axes. Intersect the
    # candidates before deciding which transforms the ranks can skip.
    mask = axis < 0 ? 0 : iszero(axis) ? 7 : 1 << (axis - 1)
    gradient && (mask |= 8)
    candidates = MPI.Allreduce(st._legacy_projection ? 0 : mask, MPI.BAND, st.g.fft.comm)
    iszero(candidates) && return (false, -1, nothing)
    if !iszero(candidates & 8) && _implicit_plane_agreement(st, src, 0) !== nothing
        return (true, 0, nothing)
    end
    for d = 1:3
        iszero(candidates & (1 << (d - 1))) && continue
        bounds = _implicit_plane_agreement(st, src, d)
        bounds === nothing || return (false, d, bounds)
    end
    return (false, -1, nothing)
end

# The plane test already has the complete line on each rank. Use it
# directly so that opposite modes of a polarization need no further
# exchange, even when a pencil boundary separates them. Replicate only
# the one-dimensional response and write back the locally owned cells.
function _implicit_pencil_paired_axis!(out, N, axis, bounds::Vector{T}) where {T}
    st, ratio = N.state, N.ratio
    n = st.g.n[axis]
    sample = Vector{Complex{T}}(undef, n)
    result = similar(sample)
    owned = CartesianIndices(st._layout.by_rank[st._layout.rank])
    cells = length(owned)
    base = length(out) - 6cells
    t = mod1(axis + 1, 3)
    r = 6 - axis - t
    plan = HPIC.FFTW.plan_fft!(sample)
    for (electric, magnetic, sense) in ((t, r, 1), (r, t, -1))
        e, b = electric - 1, magnetic + 2
        # Maximum and negated minimum each occupy n entries per row.
        # For constant input copyto! has already given the exact answer.
        any(j -> bounds[2n*e+j] != bounds[2n*e+1] || bounds[2n*b+j] != bounds[2n*b+1], 2:n) ||
            continue
        for j = 1:n
            sample[j] = complex(bounds[2n*e+j], ratio * bounds[2n*b+j])
        end
        plan * sample
        HPIC._implicit_em_paired_modes!(result, sample, N.t[axis], sense, 1)
        inv(plan) * result
        for (i, I) in enumerate(owned)
            z = result[I[axis]]
            out[base+cells*e+i] = real(z)
            out[base+cells*b+i] = imag(z) / ratio
        end
    end
    return out
end

# The same vacuum Maxwell inverse as the serial solver. Each rank owns a
# different set of spectral modes, with the output pencil's permutation.
function mul!(
    out::Vector{T},
    N::HPIC._ImplicitEMVacuumInverse{<:DistributedImplicitEMPIC{T}},
    src::Vector{T},
) where {T}
    g, ratio = N.state.g, N.ratio
    comm, context = g.fft.comm, _PENCIL_IMPLICIT_CONTEXT
    electric_waves = (g.spectral, g.spectral_work...)
    packed = N.magnetic === nothing
    spectra = packed ? electric_waves : (electric_waves..., N.magnetic...)
    input = parent(g.physical)
    cells = length(input)
    electric(c) = length(src) - (7 - c) * cells
    copyto!(out, src)
    gradient, axis, bounds = _implicit_pencil_vacuum_axes(N.state, src)
    gradient && return out
    if packed && axis > 0
        HPIC._mpi_collective_stage(comm, context, "paired axial inverse") do
            _implicit_pencil_paired_axis!(out, N, axis, bounds)
            nothing
        end
        return out
    end
    axial(c) = axis > 0 && (c == axis || c == axis + 3)
    for (c, wave) in enumerate(spectra)
        if axial(c)
            fill!(parent(wave), zero(Complex{T}))
            continue
        end
        e = electric(c)
        for i in eachindex(input)
            input[i] = packed ? complex(src[e+i], ratio * src[e+3cells+i]) : complex(src[e+i])
        end
        HPIC.distributed_fft_forward!(wave, g.fft, g.physical)
    end
    HPIC._mpi_collective_stage(comm, context, "vacuum inverse") do
        waves = map(PencilArrays.global_view, spectra)
        for I in CartesianIndices(first(waves))
            if axis > 0 && any(d -> d != axis && I[d] != 1, 1:3)
                for wave in waves
                    wave[I] = zero(Complex{T})
                end
                continue
            end
            t = ntuple(d -> N.t[d][I[d]], 3)
            if packed
                HPIC._implicit_em_vacuum_mode!(waves, t, I)
            else
                HPIC._implicit_em_separate_mode!(waves, t, I, N)
            end
        end
    end
    for (c, wave) in enumerate(spectra)
        axial(c) && continue
        e = electric(c)
        HPIC.distributed_fft_inverse!(g.physical, g.fft, wave)
        for i in eachindex(input)
            out[e+i] = real(input[i])
            packed && (out[e+3cells+i] = imag(input[i]) / ratio)
        end
    end
    return out
end

# A local bad orbit or kick rejects this probe on every rank. All ranks must
# take the same shrink/backtrack branch. Other errors abort the solve.
function _implicit_trial(f, st, phase)
    value = HPIC._mpi_collective_stage(st.g.fft.comm, _PENCIL_IMPLICIT_CONTEXT, phase) do
        try
            f()
        catch err
            err isa HPIC._ImplicitEMTrialError || rethrow()
            err
        end
    end
    failed = value isa HPIC._ImplicitEMTrialError
    HPIC._implicit_pic_any(st, failed) &&
        throw(failed ? value : HPIC._ImplicitEMTrialError(:remote_trial))
    return value
end

# Ownership always uses the wrapped lower cell. CIC uses offsets 0:1,
# TSC and PCS at most -1:2. The scatter and gather windows allow an
# extra cell of drift, so the same nearby test covers all three shapes.
function _implicit_nearby(st, species)
    g = st.g
    owned = st._layout.by_rank[st._layout.rank]
    for ps in species, p in eachindex(ps.weight)
        node = _pencil_particle_anchor(ps, g, p)
        for d in eachindex(node)
            r = owned[d]
            node[d] in r || node[d] == mod1(first(r) - 1, g.n[d]) || return false
        end
    end
    return true
end

# A midpoint can be arbitrarily far from its opening cell. Temporarily give
# each *private midpoint copy* a return address in place of its provenance.
# The opening and endpoint rows retain their actual IDs and tags, which need
# not be unique. Thus the distributed stencil block is limited to an owned
# pencil plus its stencil halo even for steps across many pencils.
function _implicit_midpoint_routes!(st)
    offset = 0
    for (s, ps) in enumerate(st.work.midpoint_species)
        st.work.mobile[s] || continue
        fill!(ps.tag, UInt32(st._layout.rank))
        for p in eachindex(ps.id)
            ps.id[p] = UInt64(offset + p)
        end
        offset += length(ps.weight)
    end
    return nothing
end

function _implicit_return_forces!(
    st::DistributedImplicitEMPIC{T},
    mid,
    electric,
    magnetic,
) where {T}
    comm, context, w = st.g.fft.comm, _PENCIL_IMPLICIT_CONTEXT, st.work
    Row = Tuple{Int,NTuple{3,T},NTuple{3,T}}
    function place!(seen, index, e, b)
        1 <= index <= length(seen) && !seen[index] ||
            throw(ArgumentError("invalid implicit midpoint return address"))
        seen[index] = true
        for d = 1:3
            w.Ep[d][index], w.Bp[d][index] = e[d], b[d]
        end
    end
    seen, outgoing = HPIC._mpi_collective_stage(comm, context, "midpoint force routing") do
        seen = falses(length(w.Ep[1]))
        packets = [Row[] for _ in st._layout.by_rank]
        for (s, ps) in enumerate(mid)
            for p in eachindex(ps.weight)
                rank = Int(ps.tag[p])
                row = (Int(ps.id[p]), map(a -> a[p], electric[s]), map(a -> a[p], magnetic[s]))
                if rank == st._layout.rank
                    place!(seen, row...)
                else
                    push!(packets[rank], row)
                end
            end
        end
        bytes =
            map(rows -> isempty(rows) ? UInt8[] : HPIC._serialize_mpi_payload(rows), packets)
        seen, bytes
    end
    incoming = HPIC._mpi_alltoallv_bytes(outgoing, comm)
    HPIC._mpi_collective_stage(comm, context, "midpoint force assembly") do
        for packet in incoming
            isempty(packet) && continue
            for row in HPIC._deserialize_mpi_payload(Vector{Row}, packet)
                place!(seen, row...)
            end
        end
        all(seen) || throw(ArgumentError("implicit midpoint forces are incomplete"))
    end
    return nothing
end

# A component that depends only on its own axis has zero curl. As on
# the serial grid, subtract a nearly constant plane in scratch only.
# Every pencil must use the same level, even when it sees no variation
# locally. The global maximum and minimum also bound the subtraction
# within a factor of two, so none of the transverse signal is rounded away.
function _implicit_pencil_curl!(out, fields, scratch, bounds, owned, g, start)
    reduced = ntuple(Val(3)) do d
        field = parent(fields[d])
        input = field
        offset = start + 2sum(g.n[1:(d-1)]; init = 0)
        for (j, i) in enumerate(owned[d])
            level = bounds[offset+i]
            iszero(level) && continue
            spread = level + bounds[offset+i+g.n[d]]
            spread <= sqrt(eps(eltype(field))) * abs(level) || continue
            input === field && (input = copyto!(parent(scratch[d]), field))
            selectdim(input, d, j) .-= level
        end
        input === field ? fields[d] : scratch[d]
    end
    return SpectralOperators.curl!(out, reduced, g)
end

# A line crossing pencils must use the same offset on each of them.
# Group the two transverse inputs by derivative axis. The probe scratch
# is free by this point and can be reused for the second vector field.
function HPIC._implicit_em_line_check!(st::DistributedImplicitEMPIC{T}, z) where {T}
    w = st.work
    pencil = PencilArrays.pencil(st.g.physical)
    wrap(a) = PencilArrays.PencilArray(pencil, a)
    function check!(out, field, before, after)
        vectors = ((field[2], field[3], field[1]), (field[3], field[1], field[2]))
        bounds = ntuple(d -> _implicit_line_bounds(w, vectors, 2, pencil, Val(d)), Val(3))
        return HPIC._implicit_em_line_curl!(st, out, field, before, after, bounds, wrap)
    end
    e = check!(w.curlE, w.midpoint.E, w.old.E, w.endpoint.E)
    b = check!(w.curlB, w.midpoint.B, w.old.B, w.endpoint.B)
    e.changed || b.changed || return nothing
    metrics = _implicit_trial(st, "line-centered Maxwell rows") do
        HPIC._implicit_em_field_rows!(
            nothing,
            st,
            z,
            true,
            3length(w.Ep[1]),
            zero(T),
            e.factors,
            b.factors,
        )
    end
    return _implicit_pencil_maxima(st, metrics)
end

function HPIC._implicit_em_residual!(out, st::DistributedImplicitEMPIC{T}, z, final::Bool) where {T}
    w, g, context = st.work, st.g, _PENCIL_IMPLICIT_CONTEXT
    endpoint, midpoint, moving, nearby = _implicit_trial(st, "trial orbits") do
        HPIC._implicit_em_unpack!(w, g, z, HPIC._implicit_em_reduce_turns(st))
        # Fixed species contribute to the endpoint charge only.
        moving = all(w.mobile) ? w.midpoint_species : w.midpoint_species[w.mobile]
        nearby = _implicit_nearby(st, w.endpoint_species) && _implicit_nearby(st, moving)
        _implicit_pencils(g, w.endpoint), _implicit_pencils(g, w.midpoint), moving, nearby
    end
    # Even a single distant trial requires the same routing collectives
    # on every rank. Never reorder a GMRES unknown or a published marker.
    direct = HPIC._implicit_pic_all(st, nearby)
    if direct
        closing, mid = w.endpoint_species, moving
    else
        _implicit_midpoint_routes!(st)
        closing = _pencil_migrate(w.endpoint_species, g, st._layout, context)
        mid = _pencil_migrate(moving, g, st._layout, context)
    end
    charge = _pencil_deposit_charge!(endpoint.rho_np1, st, closing, context; trial = true)
    current = _pencil_deposit_moments!(
        endpoint.Jraw,
        mid,
        g,
        st._layout,
        (zero(T), zero(T), zero(T)),
        (1, 2, 3),
        st.shape,
        context;
        trial = true,
    )
    opening = PencilArrays.PencilArray(PencilArrays.pencil(g.physical), w.old.rho_n)
    projection, density_change, identity = _implicit_pencil_projection(
        st,
        (w.endpoint.Jraw..., w.endpoint.E..., w.endpoint.B...),
        (w.old.rho_n, w.endpoint.rho_np1);
        overflow = charge === :overflow ? 2 : current === :overflow ? 1 : 0,
        # An old file retains the original FFT order for solved changes.
        # If the opening iterate already solves the equations, even a
        # legacy file must not acquire a fictitious field increment.
        legacy = st._legacy_projection && !(final && iszero(w.newton_iterations)),
    )
    if identity[1]
        foreach(copyto!, w.endpoint.J, w.endpoint.Jraw)
    else
        _pencil_empic_constraint!(
            st,
            endpoint.J,
            endpoint.Jraw,
            opening,
            endpoint.rho_np1,
            w.h,
            Val(true),
            context;
            projection = projection[1:3],
            density_change,
        )
    end
    if !identity[2]
        _pencil_empic_constraint!(
            st,
            endpoint.E,
            endpoint.E,
            endpoint.rho_np1,
            nothing,
            one(T),
            Val(false),
            context;
            projection = projection[4:6],
        )
    end
    identity[3] || _pencil_project_divfree!(endpoint.B, g, projection[7:9])
    owned = st._layout.by_rank[st._layout.rank]
    curlE, curlB, scratch, bounds = _implicit_trial(st, "field midpoint") do
        HPIC._implicit_em_midpoint!(w)
        wrap(a) = PencilArrays.PencilArray(PencilArrays.pencil(g.physical), a)
        fields = (w.midpoint.E..., w.midpoint.B...)
        planes = HPIC._implicit_em_planes(fields, g.n, owned)
        map(wrap, w.curlE), map(wrap, w.curlB), map(wrap, w.divergence), planes
    end
    MPI.Allreduce!(bounds, MPI.MAX, g.fft.comm)
    _implicit_pencil_curl!(curlE, midpoint.E, scratch, bounds, owned, g, 0)
    _implicit_pencil_curl!(curlB, midpoint.B, scratch, bounds, owned, g, 2sum(g.n))
    groups = (midpoint.E, midpoint.B)
    electric, magnetic = _pencil_gather_fields(
        groups,
        mid,
        g,
        st._layout,
        context,
        st.shape,
        Val(:implicit);
        destination = direct ? (w.Ep, w.Bp) : nothing,
    )
    direct || _implicit_return_forces!(st, mid, electric, magnetic)
    metrics = _implicit_trial(st, "coupled defects") do
        HPIC._implicit_em_defects!(Returns(nothing), out, st, z, final)
    end
    return _implicit_pencil_maxima(st, metrics)
end
