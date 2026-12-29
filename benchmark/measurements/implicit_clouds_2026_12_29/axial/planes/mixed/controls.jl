# Historical inverse and two experimental controls for this benchmark only.
# The methods share the package data structures and transform plans.
function _audit_old!(
    out::Vector{T},
    N::_ImplicitEMVacuumInverse{<:ImplicitEMPICStepper{D,T}},
    src::Vector{T},
) where {D,T}
    g, ratio = N.state.g, N.ratio
    electric_waves, cells = (g.cbuf, g.tbuf, g.abuf), length(g.cbuf)
    packed = N.magnetic === nothing
    waves = packed ? electric_waves : (electric_waves..., N.magnetic...)
    electric(c) = length(src) - (7 - c) * cells
    copyto!(out, src)
    for (c, wave) in enumerate(waves)
        e = electric(c)
        for i in eachindex(wave)
            wave[i] = packed ? complex(src[e+i], ratio * src[e+3cells+i]) : complex(src[e+i])
        end
        g.plan * wave
    end
    for I in CartesianIndices(g.cbuf)
        t = ntuple(d -> d <= D ? N.t[d][I[d]] : zero(T), Val(3))
        if packed
            _implicit_em_vacuum_mode!(waves, t, I)
        else
            _implicit_em_separate_mode!(waves, t, I, N)
        end
    end
    for (c, wave) in enumerate(waves)
        e = electric(c)
        g.iplan * wave
        for i in eachindex(wave)
            out[e+i] = real(wave[i])
            packed && (out[e+3cells+i] = imag(wave[i]) / ratio)
        end
    end
    return out
end

function _audit_drop!(
    out::Vector{T},
    N::_ImplicitEMVacuumInverse{<:ImplicitEMPICStepper{D,T}},
    src::Vector{T},
) where {D,T}
    g, ratio = N.state.g, N.ratio
    electric_waves, cells = (g.cbuf, g.tbuf, g.abuf), length(g.cbuf)
    packed = N.magnetic === nothing
    waves = packed ? electric_waves : (electric_waves..., N.magnetic...)
    electric(c) = length(src) - (7 - c) * cells
    copyto!(out, src)
    gradient, axis = D == 1 ? (false, 1) : _implicit_em_vacuum_axes(src, g.n)
    gradient && return out
    # For variation on just one axis, the axial rows have zero curl. Their
    # inverse is the identity. Packing them into one complex transform
    # can replace a weak guide field with roundoff from the electric row.
    axial(c) = axis > 0 && (c == axis || c == axis + 3)
    for (c, wave) in enumerate(waves)
        if axial(c)
            fill!(wave, zero(Complex{T}))
            continue
        end
        e = electric(c)
        for i in eachindex(wave)
            wave[i] = packed ? complex(src[e+i], ratio * src[e+3cells+i]) : complex(src[e+i])
        end
        g.plan * wave
    end
    for I in CartesianIndices(g.cbuf)
        t = ntuple(d -> d <= D ? N.t[d][I[d]] : zero(T), Val(3))
        if packed
            _implicit_em_vacuum_mode!(waves, t, I)
        else
            _implicit_em_separate_mode!(waves, t, I, N)
        end
    end
    for (c, wave) in enumerate(waves)
        axial(c) && continue
        e = electric(c)
        g.iplan * wave
        for i in eachindex(wave)
            out[e+i] = real(wave[i])
            packed && (out[e+3cells+i] = imag(wave[i]) / ratio)
        end
    end
    return out
end

function _audit_retain!(
    out::Vector{T},
    N::_ImplicitEMVacuumInverse{<:ImplicitEMPICStepper{D,T}},
    src::Vector{T},
) where {D,T}
    g, ratio = N.state.g, N.ratio
    electric_waves, cells = (g.cbuf, g.tbuf, g.abuf), length(g.cbuf)
    packed = N.magnetic === nothing
    waves = packed ? electric_waves : (electric_waves..., N.magnetic...)
    electric(c) = length(src) - (7 - c) * cells
    copyto!(out, src)
    gradient, axis = D == 1 ? (false, 1) : _implicit_em_vacuum_axes(src, g.n)
    gradient && return out
    # For variation on just one axis, the axial rows have zero curl. Their
    # inverse is the identity. Packing them into one complex transform
    # can replace a weak guide field with roundoff from the electric row.
    axial(c) = axis > 0 && (c == axis || c == axis + 3)
    for (c, wave) in enumerate(waves)
        # Preserve the transverse transform inputs on multidimensional
        # meshes. Finite FFTs of a repeated line can retain tiny off-axis
        # modes, so removing a channel changes unrelated transverse bits.
        if D == 1 && axial(c)
            fill!(wave, zero(Complex{T}))
            continue
        end
        e = electric(c)
        for i in eachindex(wave)
            wave[i] = packed ? complex(src[e+i], ratio * src[e+3cells+i]) : complex(src[e+i])
        end
        g.plan * wave
    end
    for I in CartesianIndices(g.cbuf)
        t = ntuple(d -> d <= D ? N.t[d][I[d]] : zero(T), Val(3))
        if packed
            _implicit_em_vacuum_mode!(waves, t, I)
        else
            _implicit_em_separate_mode!(waves, t, I, N)
        end
    end
    for (c, wave) in enumerate(waves)
        axial(c) && continue
        e = electric(c)
        g.iplan * wave
        for i in eachindex(wave)
            out[e+i] = real(wave[i])
            packed && (out[e+3cells+i] = imag(wave[i]) / ratio)
        end
    end
    return out
end

# Axial bypass from b0e364f9.
function _audit_axial!(
    out::Vector{T},
    N::_ImplicitEMVacuumInverse{<:ImplicitEMPICStepper{D,T}},
    src::Vector{T},
) where {D,T}
    g, ratio = N.state.g, N.ratio
    electric_waves, cells = (g.cbuf, g.tbuf, g.abuf), length(g.cbuf)
    packed = N.magnetic === nothing
    waves = packed ? electric_waves : (electric_waves..., N.magnetic...)
    electric(c) = length(src) - (7 - c) * cells
    copyto!(out, src)
    gradient, axis = D == 1 ? (false, 1) : _implicit_em_vacuum_axes(src, g.n)
    gradient && return out
    # For variation on just one axis, the axial rows have zero curl. Their
    # inverse is the identity. Packing them into one complex transform
    # can replace a weak guide field with roundoff from the electric row.
    axial(c) = axis > 0 && (c == axis || c == axis + 3)
    for (c, wave) in enumerate(waves)
        # Omit the forward transform too. Even separate FFTs can put
        # a repeated line into off-axis modes, swamping a weak pulse.
        if axial(c)
            fill!(wave, zero(Complex{T}))
            continue
        end
        e = electric(c)
        for i in eachindex(wave)
            wave[i] = packed ? complex(src[e+i], ratio * src[e+3cells+i]) : complex(src[e+i])
        end
        g.plan * wave
    end
    for I in CartesianIndices(g.cbuf)
        t = ntuple(d -> d <= D ? N.t[d][I[d]] : zero(T), Val(3))
        if packed
            _implicit_em_vacuum_mode!(waves, t, I)
        else
            _implicit_em_separate_mode!(waves, t, I, N)
        end
    end
    for (c, wave) in enumerate(waves)
        axial(c) && continue
        e = electric(c)
        g.iplan * wave
        for i in eachindex(wave)
            out[e+i] = real(wave[i])
            packed && (out[e+3cells+i] = imag(wave[i]) / ratio)
        end
    end
    return out
end
