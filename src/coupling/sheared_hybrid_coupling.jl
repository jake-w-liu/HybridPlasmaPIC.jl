# Exact collection moments and complete gather use the existing canonical TSC
# and Hall iterator. Positions here are logical; velocity/current are Cartesian.
function _sheared_moments!(st, species)
    Q = _exact_rational
    f = st.work.fields
    T = eltype(f.n)
    _charged_moments!(
        I -> 1,
        (f.n, f.Ji...),
        st.work.moments,
        species,
        st.g,
        TSC(),
        Val(:periodic),
        (prod(Q, st.g.dx),),
    ) do k, value
        k == 1 ? _shear_round(T, value, "sheared charge density"; preserve_nonzero = true) :
        _shear_round(T, value, "sheared ion current")
    end
    for I in eachindex(f.n)
        f.n[I] > 0 || throw(
            ArgumentError("sheared actual density must be strictly positive; no floor is supplied"),
        )
        f.ninv[I] =
            _shear_round(T, inv(Q(f.n[I])), "sheared reciprocal density"; preserve_nonzero = true)
        for c = 1:3
            f.ui[c][I] = _shear_round(T, Q(f.Ji[c][I]) / Q(f.n[I]), "sheared ion velocity")
        end
    end
    return nothing
end

function _sheared_gather(st, p::ParticleSet{3,T}, marker) where {T}
    stencil = ntuple(d -> _stencil1d(TSC(), _particle_cell_position(p, st.g, d, marker)), 3)
    stamp = CartesianIndices((3, 3, 3))
    E = _gather_vector_stencil(stencil, st.g.n, stamp, T, Val(:periodic), Val(true)) do index
        ntuple(c -> st.work.fields.E[c][index...], 3)
    end
    B = _gather_vector_stencil(stencil, st.g.n, stamp, T, Val(:periodic), Val(true)) do index
        ntuple(c -> st.work.fields.B[c][index...], 3)
    end
    return E, B
end
