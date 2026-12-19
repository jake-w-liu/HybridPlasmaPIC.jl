# Real mixed geometry: the normal stencil folds on physical endpoint nodes;
# transverse coordinates and the shape arithmetic retain their canonical owner.
function _particle_cell_position(
    ps::ParticleSet{D,T},
    op::MixedShockOperators{D,T},
    d::Int,
    p::Int,
) where {D,T}
    return _mixed_cic_cell_position(ps.x[d][p], op.L[d], op.dx[d], d)
end

function _mixed_cic_cell_position(x, extent, dx, d)
    isfinite(x) && (d == 1 ? 0 <= x <= extent : 0 <= x < extent) ||
        throw(ArgumentError("mixed CIC positions are outside their physical domain"))
    s = d == 1 ? x / dx : _periodic_cell_position(x, extent, dx)
    # Allow the cubic base plus all four one-based stencil offsets before
    # clamping. Float32/64 comparisons with Int preserve the integer bounds.
    isfinite(s) && 0 <= s <= typemax(Int) - 3 ||
        throw(ArgumentError("mixed CIC cell position is not safely Int-convertible"))
    return s
end

function _open_hall_cell_volumes(op)
    area = prod(_exact_rational, Base.tail(op.dx))
    return area * _exact_rational(op.sbp.H[1]), area * _exact_rational(op.sbp.H[2])
end

@inline _open_hall_end_node(ix, nx) = ix == 1 || ix == nx

function _open_hall_moments!(st::OpenHallHybrid{D,T}, f::HybridFields{D,T}, species) where {D,T}
    sums = st.work.moment
    for a in sums
        fill!(a, zero(_OpenHallQ))
    end
    for ps in species
        _deposit_exact_charged_moments!(sums, ps, st.op, st.shape, Val(:fold_x))
    end
    nx = st.op.n[1]
    face, interior = _open_hall_cell_volumes(st.op)
    floor = _open_hall_physics(st.model, T)
    for I in CartesianIndices(f.n)
        volume = _open_hall_end_node(I[1], nx) ? face : interior
        density = _from_exact(T, sums[1][I] / volume)
        isfinite(density) && density >= floor || throw(
            ArgumentError(
                "open Hall ion density at $I is $density. It must be finite and at least $floor.",
            ),
        )
        f.n[I] = density
        for c = 1:3
            momentum = _from_exact(T, sums[c+1][I] / volume)
            isfinite(momentum) || throw(
                ArgumentError(
                    "open Hall ion momentum component $c at $I is $momentum. It must be finite.",
                ),
            )
            f.ui[c][I] = momentum
        end
    end
    _normalize_ion_moments!(f.n, f.ui, floor)
    all(a -> all(isfinite, a), f.ui) ||
        throw(ArgumentError("open Hall normalized ion velocity crosses its materialized range"))
    return nothing
end

function _open_hall_complete_fields!(st::OpenHallHybrid, f::HybridFields; ion_force = false)
    w = st.work.hall
    # The axial branch checks the represented electric equation before
    # selecting the friction-free kick or the full induction field.
    pressure = st.thermal === nothing ? nothing : f.pe
    planar_pressure = _open_hall_planar_donor(st) !== nothing
    donor = _open_hall_multidim_donor(st)
    donor_gradient = if donor === nothing
        nothing
    else
        pressure === nothing && throw(ArgumentError("open Hall donor transport requires pressure"))
        _open_hall_donor_gradient(donor.graph, pressure)
    end
    underflows = _mixed_hall_electric!(
        f.B,
        f.n,
        f.ui,
        _open_hall_ideal_model(st),
        st.op,
        w;
        pressure,
        planar_pressure,
        donor_gradient,
    )
    inertia = _open_hall_inertia(st)
    inertia !== nothing &&
        underflows &&
        throw(ArgumentError("open Hall axial completion: the Ohm field underflows as a whole"))
    _open_hall_complete_inertia!(st, w.E, inertia, ion_force)
    copyto!(f.pe, w.pe)
    copyto!(f.ninv, w.ninv)
    for (out, input) in ((f.E, w.E), (f.J, w.J), (f.gradp, w.gradp), (f.lapJ, w.lapJ))
        for c in eachindex(out)
            copyto!(out[c], input[c])
        end
    end
    f.floor_count[] = w.floor_count[]
    return nothing
end

function _open_hall_gather!(st::OpenHallHybrid{D,T}, ps, fields) where {D,T}
    n = nparticles(ps)
    Ep, Bp = st.work.Ep, st.work.Bp
    for a in (Ep..., Bp...)
        length(a) >= n ||
            throw(DimensionMismatch("open Hall particle gather capacity was not prepared"))
    end
    shape = st.shape
    stamp = CartesianIndices(ntuple(_ -> width(shape), D))
    for p = 1:n
        stencil = ntuple(d -> _stencil1d(shape, _particle_cell_position(ps, st.op, d, p)), D)
        E = _gather_vector_stencil(stencil, st.op.n, stamp, T, Val(:fold_x), Val(true)) do idx
            ntuple(c -> fields.E[c][idx...], 3)
        end
        B = _gather_vector_stencil(stencil, st.op.n, stamp, T, Val(:fold_x), Val(true)) do idx
            ntuple(c -> fields.B[c][idx...], 3)
        end
        for c = 1:3
            Ep[c][p], Bp[c][p] = E[c], B[c]
        end
    end
    return nothing
end

function _open_hall_grid_charge(st, f)
    face_sum = interior_sum = zero(_OpenHallQ)
    nx = st.op.n[1]
    for I in CartesianIndices(f.n)
        density = _exact_rational(f.n[I])
        if _open_hall_end_node(I[1], nx)
            face_sum += density
        else
            interior_sum += density
        end
    end
    face, interior = _open_hall_cell_volumes(st.op)
    return face * face_sum + interior * interior_sum
end
