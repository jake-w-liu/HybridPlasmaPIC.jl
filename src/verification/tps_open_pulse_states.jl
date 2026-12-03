# Exact restriction, not refitting: enrich the stored orbit state while leaving
# its source and spatial observation polynomials unchanged.
function _split(o, h)
    h == 1 && return o
    d, ds, ns = size(o.u0)
    q = K.LegendreRule(d + 2)
    W = ((2 .* (0:d-1) .+ 1) ./ 2) .* (K._legendre(q.x, d)' .* q.w')
    u0 = zeros(d, ds, h * ns)
    ux = similar(u0)
    for j = 1:h
        A = W * K._legendre((2(j - 1) .+ q.x .+ 1) ./ h .- 1, d)
        for k = 1:ns
            n = (k - 1) * h + j
            mul!(view(u0, :, :, n), A, view(o.u0, :, :, k))
            mul!(view(ux, :, :, n), A, view(o.ux, :, :, k))
        end
    end
    return K.OrbitLegs(
        o.periodic,
        o.h,
        o.weight,
        repeat(o.width ./ h; inner = h),
        repeat(o.cell; inner = h),
        u0,
        ux,
    )
end

struct LegKernel
    ee::Vector{ComplexF64}
    lm::Matrix{ComplexF64}
    lp::Matrix{ComplexF64}
    ll::Array{ComplexF64,3}
    wrap::Matrix{ComplexF64}
    firstwrap::Int
end
function _kernel(rule, o, s, sigma)
    ee, lm, lp, ll = K._phase(rule, s, o.width; damping = sigma)
    ns = length(ee)
    firstwrap = ns + 1
    tail = 1.0 + 0im
    wrap = zero(lp)
    if o.periodic
        denom = -expm1(-s * sum(o.width) - dot(o.width, sigma))
        for i = ns:-1:1
            iszero(tail) && break
            firstwrap = i
            wrap[:, i] = view(lp, :, i) .* (tail / denom)
            tail *= ee[i]
        end
    end
    return LegKernel(ee, lm, lp, ll, wrap, firstwrap)
end

# States are unnormalized phase polynomial coefficients. _resolve! outputs
# *moments*, not coefficients. The input and output may alias: ending trace is
# collected before writing the local block and the periodic inflow is known.
function _resolve!(Y, A, X, ::Val{D}) where {D}
    ns = size(X, 2)
    incoming = 0.0 + 0im
    @inbounds for i = A.firstwrap:ns, l = 1:D
        incoming += A.wrap[l, i] * X[l, i]
    end
    @inbounds for i = 1:ns
        ending = A.ee[i] * incoming
        # A tuple makes an in-place call safe without a per-leg heap allocation.
        x = ntuple(k -> X[k, i], Val(D))
        for k = 1:D
            ending += A.lp[k, i] * x[k]
        end
        for l = 1:D
            y = A.lm[l, i] * incoming
            for k = 1:D
                y += A.ll[l, k, i] * x[k]
            end
            Y[l, i] = y
        end
        incoming = ending
    end
    return Y
end

struct OrbitMemory
    geo::K.OrbitLegs
    drive::Matrix{ComplexF64} # (Ex,Ey,Ez,By,Bz) vertices for each channel
    vertex::Matrix{ComplexF64} # weighted current vertices
    kernels::Vector{LegKernel}
    mass::Matrix{Float64}
    invmass::Matrix{Float64}
    state::Array{ComplexF64,3}
    history::Array{ComplexF64,3}
    force::Array{ComplexF64,3}

    function OrbitMemory(
        geo::K.OrbitLegs,
        drive::Matrix{ComplexF64},
        vertex,
        kernels::Vector{LegKernel},
        mass,
        invmass,
        state,
        history,
        force,
    )
        return new(geo, drive, vertex, kernels, mass, invmass, state, history, force)
    end
end
function _orbit_memory(g::K.OrbitModel, o::K.OrbitLegs, f, df, s, sig, h)
    o = _split(o, h)
    d = g.phase.d
    ns = length(o.width)
    mass = transpose(o.width) ./ (2 .* (0:d-1) .+ 1)
    damping = [c == 0 ? 0.0 : sig[c] for c in o.cell]
    kernels = [_kernel(g.phase, o, s + im * b, damping) for b in g.beta]
    drive = Matrix{ComplexF64}(undef, 5, size(g.vertices, 2))
    for (channel, vertex) in enumerate(eachcol(g.vertices))
        forces = K._force_vertices(vertex, f, df)
        for field = 1:5
            drive[field, channel] = forces[field]
        end
    end
    st = zeros(ComplexF64, d, ns, length(kernels))
    return OrbitMemory(
        o,
        drive,
        o.weight .* g.vertices,
        kernels,
        mass,
        1 ./ mass,
        st,
        zero(st),
        zero(st),
    )
end

function _history!(o, spec)
    for (j, k) in enumerate(o.kernels)
        _resolve!(view(o.history, :, :, j), k, view(o.state, :, :, j), spec)
    end
end

function _orbit_drive!(o, F, ::Val{D}) where {D}
    g = o.geo
    ds = size(g.u0, 2)
    @inbounds for (j, c) in enumerate(g.cell), l = 1:D
        x = y = z = by = bz = 0.0 + 0im
        if c != 0
            for k = 1:ds
                a = g.u0[l, k, j]
                b = g.ux[l, k, j]
                x += b * F[k, c, 1]
                y += a * F[k, c, 2]
                z += a * F[k, c, 3]
                by += b * F[k, c, 5]
                bz += b * F[k, c, 6]
            end
        end
        for q in axes(o.force, 3)
            o.force[l, j, q] =
                x * o.drive[1, q] +
                y * o.drive[2, q] +
                z * o.drive[3, q] +
                by * o.drive[4, q] +
                bz * o.drive[5, q]
        end
    end
end

# Observe either phase moments returned by a causal sweep, or coefficients
# of the physical state (in which case insert the diagonal phase mass).
function _observe!(J, rho, o, Z, mass::Bool, ::Val{D}) where {D}
    g = o.geo
    ds = size(g.u0, 2)
    @inbounds for (j, c) in enumerate(g.cell)
        c == 0 && continue
        for l = 1:D
            x = y = z = 0.0 + 0im
            for q in axes(Z, 3)
                b = Z[l, j, q]
                x += o.vertex[1, q] * b
                y += o.vertex[2, q] * b
                z += o.vertex[3, q] * b
            end
            if mass
                w = o.mass[l, j]
                x *= w
                y *= w
                z *= w
            end
            for k = 1:ds
                a = g.u0[l, k, j]
                b = g.ux[l, k, j]
                J[k, c, 1] += b * x
                J[k, c, 2] += a * y
                J[k, c, 3] += a * z
                isnothing(rho) || (rho[k, c] += a * x)
            end
        end
    end
end

function _orbit_advance!(o, F, s, D)
    _orbit_drive!(o, F, D)
    for (q, k) in enumerate(o.kernels)
        drive = view(o.force, :, :, q)
        _resolve!(drive, k, drive, D)
        @inbounds @simd for i in eachindex(drive)
            o.state[i+length(drive)*(q-1)] =
                2o.invmass[i] * (s * o.history[i+length(drive)*(q-1)] + drive[i]) -
                o.state[i+length(drive)*(q-1)]
        end
    end
end

# Fixed-real-shift cold solves. Cache the *same* block LU as cold_action,
# never its value at a complex pole. Cell, Hermite and field spaces retain
# their separate normalizations.
struct ColdMemory
    core::K.ColdCore
    lus::Vector{Vector{LU{ComplexF64,Matrix{ComplexF64},Vector{Int}}}}
    ups::Vector{Vector{Matrix{ComplexF64}}}
    state::Array{ComplexF64,3}
    history::Array{ComplexF64,3}

    function ColdMemory(
        core::K.ColdCore,
        lus::Vector{Vector{LU{ComplexF64,Matrix{ComplexF64},Vector{Int}}}},
        ups::Vector{Vector{Matrix{ComplexF64}}},
        state,
        history,
    )
        return new(core, lus, ups, state, history)
    end
end
function _cold_memory(c::K.ColdCore, s)
    block = c.d * c.nx
    ups = Vector{Matrix{ComplexF64}}[]
    lus = Vector{LU{ComplexF64,Matrix{ComplexF64},Vector{Int}}}[]
    for b in c.frequencies
        upper = Matrix{ComplexF64}[]
        fac = LU{ComplexF64,Matrix{ComplexF64},Vector{Int}}[]
        shift = s + im * b
        for i = 1:c.n
            a = K._cold_shifted_block(c.diagonal[i], shift)
            i > 1 && mul!(a, c.lower, upper[end], -1.0, 1.0)
            u = lu!(a)
            push!(fac, u)
            i < c.n && push!(upper, u \ c.upper)
        end
        push!(lus, fac)
        push!(ups, upper)
    end
    st = zeros(ComplexF64, block, c.n, length(lus))
    return ColdMemory(c, lus, ups, st, zero(st))
end
function _cold_solve!(a, rhs, q)
    c = a.core
    for i = 1:c.n
        v = view(rhs, :, i)
        i > 1 && mul!(v, c.lower, view(rhs, :, i - 1), -1.0, 1.0)
        ldiv!(a.lus[q][i], v)
    end
    for i = c.n-1:-1:1
        mul!(view(rhs, :, i), a.ups[q][i], view(rhs, :, i + 1), -1.0, 1.0)
    end
end
function _cold_history!(a)
    copyto!(a.history, a.state)
    for q in axes(a.state, 3)
        _cold_solve!(a, view(a.history, :, :, q), q)
    end
end
function _cold_current!(J, rho, a, Z, off)
    c = a.core
    d = c.d
    for q in axes(Z, 3), i = 1:c.n
        for j = 1:3
            k = Int(j == 1) * d
            v = c.vertices[j, q]
            mul!(view(J, :, i + off, j), c.densityroot[i], view(Z, k+1:k+d, i, q), v, 1)
        end
        isnothing(rho) || mul!(
            view(rho, :, i + off),
            c.densityroot[i],
            view(Z, 1:d, i, q),
            c.vertices[1, q] / T.VT,
            1,
        )
    end
end
function _cold_advance!(a, F, s, off)
    c = a.core
    d = c.d
    drive = zeros(ComplexF64, c.nx * d, c.n)
    for q in axes(a.state, 3)
        fill!(drive, 0)
        for i = 1:c.n, j = 1:3
            k = Int(j == 1) * d
            mul!(
                view(drive, k+1:k+d, i),
                c.densityroot[i],
                view(F, 1:d, i + off, j),
                conj(c.vertices[j, q]),
                1,
            )
        end
        _cold_solve!(a, drive, q)
        view(a.state, :, :, q) .=
            2 .* (s .* view(a.history, :, :, q) .+ drive) .- view(a.state, :, :, q)
    end
end
