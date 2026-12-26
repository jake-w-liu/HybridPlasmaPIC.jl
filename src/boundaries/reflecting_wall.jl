# ReflectingWall.jl — reflecting particle boundary (from particles.jl)

"""
    apply_reflecting!(ps, lo::NTuple{D}, hi::NTuple{D})

Specularly reflect particles that crossed a wall: position is mirrored back into
the box and the normal velocity component is flipped. Count is unchanged.
Assumes at most one reflection per step (true when |v·dt| < box length).
"""
function apply_reflecting!(ps::ParticleSet{D,T}, lo::NTuple{D}, hi::NTuple{D}) where {D,T}
    loT, hiT = _validated_open_interval(lo, hi, T)
    _check_particle_writes(
        ps,
        (ps.x..., ps.v[1:D]...),
        (ps.v[D+1:end]..., ps.weight, ps.id, ps.tag),
        "apply_reflecting!",
    )
    @inbounds for d = 1:D
        xd = ps.x[d]
        for p in eachindex(xd)
            isfinite(xd[p]) || throw(ArgumentError("particle position x[$d][$p] must be finite"))
        end
    end
    @inbounds for d = 1:D
        l = loT[d]
        h = hiT[d]
        xd = ps.x[d]
        vd = ps.v[d]
        for p in eachindex(xd)
            x = xd[p]
            if x < l || x >= h
                wall = x < l ? l : h
                # Doubling the wall can overflow even when the mirror image
                # lies inside the box. The rounded upper endpoint is excluded.
                image = fma(T(2), wall, -x)
                xd[p] = image == h ? prevfloat(h) : image
                vd[p] = -vd[p]
            end
        end
    end
    return ps
end
