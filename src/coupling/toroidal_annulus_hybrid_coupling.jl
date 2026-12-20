include("toroidal_annulus_material_phase.jl")

_tah_particle_arrays(p) = (p.x..., p.v..., p.weight, p.id, p.tag)

function _tah_particle_storage(p, ::Type{T}) where {T}
    p isa _ElectrostaticHostParticle{3,T} ||
        throw(ArgumentError("annular ions require grid-precision ordinary 3D host particle leaves"))
    _check_particle_storage_axes(p)
    _require_particle_ordinary_stores(p, "toroidal annulus")
    return nothing
end

function _tah_independent(arrays)
    for i in eachindex(arrays), j = 1:(i-1)
        _particle_arrays_mightalias(arrays[i], arrays[j]) &&
            throw(ArgumentError("annular public/private/source/geometry roles overlap"))
    end
    return nothing
end

function _tah_clone_species(species, ::Type{T}) where {T}
    copies = _ElectrostaticHostParticle{3,T}[]
    _pic_prepare_species_stages!(copies, species)
    return copies
end

function _tah_particle_values(p, mesh)
    isfinite(p.q) &&
        p.q > 0 &&
        isfinite(p.m) &&
        p.m > 0 &&
        all(w -> isfinite(w) && w >= 0, p.weight) &&
        all(a -> all(isfinite, a), (p.x..., p.v...)) || throw(
        ArgumentError(
            "annular particles require finite phase space, positive q/m and nonnegative weights",
        ),
    )
    all(x -> 0 <= x <= mesh.L[1], p.x[1]) ||
        throw(ArgumentError("annular particle stage leaves its admitted radial interval"))
    return nothing
end

function _particle_cell_position(
    p::ParticleSet{3,T},
    mesh::ToroidalAnnulusGrid{T},
    d::Int,
    marker::Int,
) where {T}
    x = p.x[d][marker]
    isfinite(x) && (d != 1 || 0 <= x <= mesh.L[1]) ||
        throw(ArgumentError("annular CIC coordinate is outside its logical domain"))
    coordinate = d == 1 ? x / mesh.dx[d] : _periodic_cell_position(x, mesh.L[d], mesh.dx[d])
    isfinite(coordinate) && typemin(Int) <= coordinate <= typemax(Int) - 2 ||
        throw(ArgumentError("annular CIC coordinate is not safely Int-convertible"))
    return coordinate
end

# A quotient of stored values rounded once. Native IEEE division already rounds the exact
# quotient to nearest, at both ends of the range too; other modes divide the rationals.
@inline function _tah_quotient(a::T, b::T, context; preserve_nonzero = false) where {T}
    _boris_accuracy_mode() ||
        return _tah_round(T, _exact_rational(a) / _exact_rational(b), context; preserve_nonzero)
    iszero(a) && return zero(T)
    quotient = a / b
    isfinite(quotient) && (!preserve_nonzero || !iszero(quotient)) ||
        throw(ArgumentError("$context is outside its materialized range"))
    return quotient
end

# `volumes[i, j]` is the exact cell volume of radial and poloidal ring (i, j).
function _tah_moments!(st, species, volumes)
    sums, f, mesh = st.work.moments, st.work.fields, st.mesh
    T = eltype(f.n)
    if st.material === nothing
        # Double-double rows, with exact sums only where a rounding stays undecided.
        _charged_moments!(
            (k, value) -> _tah_round(
                T,
                value,
                k == 1 ? "annular actual density" : "annular ion current";
                preserve_nonzero = k == 1,
            ),
            I -> CartesianIndex(I[1], I[2]),
            (f.n, f.Ji...),
            sums,
            species,
            mesh,
            CIC(),
            Val(:fold_x),
            volumes,
        )
    else
        foreach(a -> fill!(a, zero(_CompositeQ)), sums)
        foreach(p -> _tah_material_deposit!(sums, p, mesh), species)
        for I in CartesianIndices(f.n)
            volume = volumes[I[1], I[2]]
            f.n[I] = _tah_round(
                T,
                sums[1][I] / volume,
                "annular actual density";
                preserve_nonzero = true,
            )
            for c = 1:3
                f.Ji[c][I] = _tah_round(T, sums[c+1][I] / volume, "annular ion current")
            end
        end
    end
    for I in CartesianIndices(f.n)
        f.n[I] > 0 ||
            throw(ArgumentError("annular actual density must be positive; no floor is supplied"))
        f.ninv[I] =
            _tah_quotient(one(T), f.n[I], "annular reciprocal density"; preserve_nonzero = true)
        for c = 1:3
            f.ui[c][I] = _tah_quotient(f.Ji[c][I], f.n[I], "annular ion velocity")
        end
    end
    return nothing
end

# The logical position rate `dual[c]·v` of one marker, each component rounded once.
function _tah_position_rate(mesh::ToroidalAnnulusGrid{T}, point, velocity) where {T}
    rates = _tah_orthogonal_position_rate(mesh, point, velocity)
    rates === nothing || return rates
    geo = _tah_point_geometry(mesh, point)
    exact = map(_exact_rational, velocity)
    return ntuple(Val(3)) do c
        _tah_round(
            T,
            _tah_dot(geo.dual[c], exact),
            "annular logical position rate";
            preserve_nonzero = true,
        )
    end
end

# On an orthogonal section the reciprocal frame is the toroidal basis divided by
# (1, tau*r, tau*R), so each rate is a short sum of stored products. Returns nothing,
# for the exact path, when a rounding is undecided or the marker raises a range error.
function _tah_orthogonal_position_rate(mesh::ToroidalAnnulusGrid{T}, point, velocity) where {T}
    point isa NTuple{3,T} && velocity isa NTuple{3,T} || return nothing
    _tah_orthogonal(mesh) && mesh._directions === nothing && _boris_accuracy_mode() ||
        return nothing
    xi, u, v = point
    all(isfinite, point) && 0 <= xi <= mesh.L[1] || return nothing
    poloidal_sine, poloidal_cosine = _tah_trig(u)
    toroidal_sine, toroidal_cosine = _tah_trig(v)
    # Native addition and fma round the exact radius and major coordinate once.
    r = mesh.r_inner + xi
    R = fma(r, poloidal_cosine, mesh.R0)
    isfinite(r) && isfinite(R) && r > 0 && R > 0 || return nothing
    ps, pc, ts, tc = map(_bounded, (poloidal_sine, poloidal_cosine, toroidal_sine, toroidal_cosine))
    vx, vy, vz = map(_bounded, velocity)
    product(a, b, c) = _bounded_mul(_bounded_mul(a, b), c)
    radial = _bounded_add(
        _bounded_add(product(pc, tc, vx), product(pc, ts, vy)),
        _bounded_mul(ps, vz),
    )
    poloidal = _bounded_add(
        _bounded_add(_bounded_neg(product(ps, tc, vx)), _bounded_neg(product(ps, ts, vy))),
        _bounded_mul(pc, vz),
    )
    toroidal = _bounded_add(_bounded_neg(_bounded_mul(ts, vx)), _bounded_mul(tc, vy))
    tau = _bounded(mesh.tau)
    rates = (
        radial,
        _bounded_div(poloidal, _bounded_mul(tau, _bounded(r))),
        _bounded_div(toroidal, _bounded_mul(tau, _bounded(R))),
    )
    rounded = map(x -> _bounded_round(T, x), rates)
    all(last, rounded) || return nothing
    return map(first, rounded)
end

function _tah_gather(st, p::ParticleSet{3,T}, marker) where {T}
    mesh, f = st.mesh, st.work.fields
    st.material === nothing || return _tah_material_gather(mesh, f, p, marker)
    stencil = ntuple(d -> _stencil1d(CIC(), _particle_cell_position(p, mesh, d, marker)), 3)
    stamp = CartesianIndices((2, 2, 2))
    E = _gather_vector_stencil(stencil, mesh.n, stamp, T, Val(:fold_x), Val(true)) do index
        ntuple(c -> f.E[c][index...], 3)
    end
    B = _gather_vector_stencil(stencil, mesh.n, stamp, T, Val(:fold_x), Val(true)) do index
        ntuple(c -> f.B[c][index...], 3)
    end
    return E, B
end

function _tah_material_term(stencil, offset)
    weight = prod(d -> stencil[d].weights[offset[d]], 1:3)
    index = ntuple(d -> stencil[d].nodes[offset[d]], 3)
    return index, weight
end

function _tah_material_deposit!(sums, p, mesh)
    Q = _exact_rational
    q = Q(p.q)
    for marker in eachindex(p.weight)
        charge = q * Q(p.weight[marker])
        iszero(charge) && continue
        stencil = _tah_material_cic(mesh, ntuple(d -> p.x[d][marker], 3))
        current = ntuple(d -> charge * Q(p.v[d][marker]), 3)
        for offset in CartesianIndices((2, 2, 2))
            index, weight = _tah_material_term(stencil, offset)
            iszero(weight) && continue
            sums[1][index...] += weight * charge
            for d = 1:3
                sums[d+1][index...] += weight * current[d]
            end
        end
    end
    return nothing
end

function _tah_material_gather(mesh::ToroidalAnnulusGrid{T}, fields, p, marker) where {T}
    Q = _exact_rational
    stencil = _tah_material_cic(mesh, ntuple(d -> p.x[d][marker], 3))
    z = zero(_CompositeQ)
    electric = magnetic = (z, z, z)
    for offset in CartesianIndices((2, 2, 2))
        index, weight = _tah_material_term(stencil, offset)
        iszero(weight) && continue
        electric = map((value, field) -> value + weight * Q(field[index...]), electric, fields.E)
        magnetic = map((value, field) -> value + weight * Q(field[index...]), magnetic, fields.B)
    end
    E = map(x -> _tah_round(T, x, "annular material gathered electric field"), electric)
    B = map(x -> _tah_round(T, x, "annular material gathered magnetic field"), magnetic)
    return E, B
end
