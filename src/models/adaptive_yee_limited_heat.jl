# A balanced 3D hierarchy gives four equal fine tiles on a coarse face.
# On a periodic seam the normal coordinates of its two cells are in
# different charts. Keep the fine cell's normal coordinate and reflect
# only the two tangential coordinates through the coarse face centre.
function _ayhym_heat_tile(mesh, face, left_width, right_width)
    left_width == right_width && return _AYHYMHeatTile((0, 0))
    coarse, fine = left_width > right_width ? (face.left, face.right) : (face.right, face.left)
    normal = face.axis
    reflected = ntuple(Val(3)) do d
        if d == normal
            return (mesh.lower[fine][d] + mesh.upper[fine][d]) / 2
        end
        return mesh.lower[coarse][d] + mesh.upper[coarse][d] - (face.lower[d] + face.upper[d]) / 2
    end
    opposite = _camr_locate(mesh, reflected)
    for d = 1:3
        low, high = mesh.lower[fine][d], mesh.upper[fine][d]
        width = high - low
        mesh.upper[coarse][d] - mesh.lower[coarse][d] == 2 * width &&
            mesh.lower[opposite][d] == reflected[d] - width / 2 &&
            mesh.upper[opposite][d] == reflected[d] + width / 2 ||
            throw(ArgumentError("adaptive Yee heat needs matching opposite face tiles"))
    end
    return _AYHYMHeatTile((coarse, opposite))
end

function _ayhym_limited_heat_input(mesh, dt, spec, cap)
    length(spec) == 2 &&
        haskey(spec, :coefficient) &&
        get(spec, :reconstruction, nothing) === :limited_linear || throw(
        ArgumentError(
            "adaptive Yee reconstructed heat needs coefficient and reconstruction=:limited_linear",
        ),
    )
    raw = spec.coefficient
    raw isa _AYHYMHeatDiffusivityInput || throw(
        ArgumentError("adaptive Yee reconstructed heat requires a scalar or Cartesian triple"),
    )
    diagonal = _ayhym_heat_diagonal(_ayhym_diffusion_coefficient(raw))
    any(!iszero, diagonal) ||
        throw(ArgumentError("adaptive Yee reconstructed heat requires nonzero diffusivity"))
    return _ayhym_heat_diffusion(mesh, dt, _AYHYMLimitedHeatLaw(diagonal), cap)
end

function _ayhym_heat_diffusion(
    mesh::CartesianAMRHierarchy{3},
    dt,
    law::_AYHYMLimitedHeatLaw,
    cap;
    substeps::Union{Nothing,_AYHYMHeatSubstepPolicy} = nothing,
)
    _ayhym_require_no_substeps(substeps)
    return _ayhym_build_heat_diffusion(mesh, dt, law, law.coefficient, cap)
end

# The affine projection of four fine temperatures onto the two tangent
# directions gives offset (near - far)/2. Minmod limits this offset on
# opposite tiles equally. The two reconstructed values average to the
# coarse mean and each lies between that mean and its own fine value.
function _ayhym_heat_trace(coarse, near, far)
    a, b = near - coarse, coarse - far
    a > 0 && b > 0 && return coarse + min(a, b)
    a < 0 && b < 0 && return coarse + max(a, b)
    return coarse
end

function _ayhym_limited_jump(link, tile, density)
    a, b = density[link.left], density[link.right]
    if tile.coarse == link.left
        a = _ayhym_heat_trace(a, b, density[tile.opposite])
    elseif tile.coarse == link.right
        b = _ayhym_heat_trace(b, a, density[tile.opposite])
    end
    return a - b
end

function _ayhym_diffuse_heat!(
    energy::Vector{_CompositeQ},
    diffusion::_AYHYMHeatDiffusion{_AYHYMLimitedHeatStencil},
    coupling,
    magnetic,
)
    stencil, limits = diffusion.stencil, diffusion.maximum_transfer
    density = map(*, energy, diffusion.inverse_volume)
    transfer, outgoing = zero(energy), zero(energy)
    for i in eachindex(stencil.links, stencil.tiles)
        link = stencil.links[i]
        jump = _ayhym_limited_jump(link, stencil.tiles[i], density)
        limit = limits === nothing ? nothing : limits[i]
        amount = _ayhym_record_heat!(transfer, link.left, link.right, link.exchange * jump, limit)
        if amount > 0
            outgoing[link.left] += amount
        else
            outgoing[link.right] -= amount
        end
    end
    all(i -> outgoing[i] <= energy[i], eachindex(energy)) ||
        throw(ArgumentError("adaptive Yee reconstructed diffusion exceeds the donor energy"))
    return _ayhym_finish_heat_transfer!(energy, transfer)
end
