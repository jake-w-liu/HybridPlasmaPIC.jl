# The source stores power per physical volume, constant along the toroidal turn.
struct _AnnulusRFHeat{T}
    geometry::NamedTuple
    density::Matrix{_CompositeQ}
    electron_species::Int
    electron_power::_CompositeQ
    annulus_power::_CompositeQ
end

function _tah_rf_geometry(mesh)
    geometry = (
        n = mesh.n,
        R0 = mesh.R0,
        r_inner = mesh.r_inner,
        r_outer = mesh.r_outer,
        tau = mesh.tau,
        dx = mesh.dx,
    )
    return isone(mesh.elongation) ? geometry : merge(geometry, (; elongation = mesh.elongation))
end

function _tah_rf_config(heat)
    return (
        policy = :axisymmetric_raycon_electron_power_v1,
        electron_species = heat.electron_species,
        electron_power = heat.electron_power,
        annulus_power = heat.annulus_power,
        density = heat.density,
    )
end

function _tah_rf_bind(mesh::ToroidalAnnulusGrid{T}, heat) where {T}
    heat === nothing && return nothing
    heat isa _AnnulusRFHeat{T} && isequal(heat.geometry, _tah_rf_geometry(mesh)) ||
        throw(ArgumentError("RF heating requires its original annular mesh and precision"))
    size(heat.density) == (mesh.n[1], mesh.n[2]) &&
        all(q -> _sce_q_finite(q) && q >= 0, heat.density) &&
        _sce_q_finite(heat.electron_power) &&
        _sce_q_finite(heat.annulus_power) &&
        0 <= heat.annulus_power <= heat.electron_power &&
        heat.electron_species > 0 || throw(ArgumentError("invalid annular RF power profile"))
    actual =
        mesh.n[3] * sum(
            heat.density[I] * _tah_volume(mesh, CartesianIndex(I[1], I[2], 1)) for
            I in CartesianIndices(heat.density)
        )
    actual == heat.annulus_power || throw(ArgumentError("annular RF profile lost power"))
    return deepcopy(heat)
end

function _tah_rf_phase(st, time, step, h, elapsed)
    elapsed isa _CompositeQ && _sce_q_finite(elapsed) ||
        throw(ArgumentError("annular RF elapsed exposure must be finite"))
    if st.rf_heating === nothing || step == 0
        iszero(elapsed) || throw(ArgumentError("inactive or unadvanced annular RF phase has work"))
    else
        Q = _exact_rational
        duration = Q(h)
        valid = step == 1 ? elapsed == duration : elapsed > duration
        # The global clock rounds once per positive step. Its spacing has
        # grown monotonically, and one downward ulp bounds each rounding.
        rounding = step * (Q(time) - Q(prevfloat(time)))
        valid && abs(Q(time) - elapsed) <= rounding ||
            throw(ArgumentError("annular RF exposure differs from the completed clock"))
    end
    return nothing
end
