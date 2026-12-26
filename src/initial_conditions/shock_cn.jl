"A shock CN solve failed its true residual check; the public step was not committed."
struct ShockCNConvergenceError{T} <: Exception
    residual::T
    tolerance::T
    iterations::Int
end

function Base.showerror(io::IO, err::ShockCNConvergenceError)
    print(
        io,
        "shock CN solve failed after ",
        err.iterations,
        " iterations: residual ",
        err.residual,
        " exceeds finite tolerance ",
        err.tolerance,
    )
end

const _ShockCNParticles{T} =
    ParticleSet{3,T,Vector{T},Vector{T},Vector{T},Vector{UInt64},Vector{UInt32}}

# Transverse Fourier derivative storage for the CN operator: one grid-sized
# complex spectrum and four in-place FFTW plans bound to it at construction.
# `ky`/`kz` hold the wavenumbers, which every CN solve computes from the shock's Ly/Lz.
struct _ShockCNFourier{T<:Union{Float32,Float64},F<:Tuple,B<:Tuple}
    spectrum::Array{Complex{T},3}
    forward::F
    inverse::B
    ky::Vector{T}
    kz::Vector{T}
    function _ShockCNFourier(
        spectrum::Array{Complex{T},3},
        ky::Vector{T},
        kz::Vector{T},
    ) where {T<:Union{Float32,Float64}}
        # Default ESTIMATE planning, as in the uncached derivative. ESTIMATE
        # planning does not write to `spectrum`.
        forward = (plan_fft!(spectrum, 2), plan_fft!(spectrum, 3))
        inverse = (plan_ifft!(spectrum, 2), plan_ifft!(spectrum, 3))
        return new{T,typeof(forward),typeof(inverse)}(spectrum, forward, inverse, ky, kz)
    end
end

_ShockCNFourier(::Type{T}, dims::NTuple{3,Int}) where {T<:Union{Float32,Float64}} =
    _ShockCNFourier(zeros(Complex{T}, dims), zeros(T, dims[2]), zeros(T, dims[3]))

# Plain deepcopy would copy the FFTW plan pointers without their destroy
# finalizers, so a copy could execute plans freed with the original. Copy the
# arrays and plan them afresh instead.
function Base.deepcopy_internal(c::_ShockCNFourier{T}, dict::IdDict) where {T}
    haskey(dict, c) && return dict[c]::typeof(c)
    fresh = _ShockCNFourier(
        Base.deepcopy_internal(c.spectrum, dict)::Array{Complex{T},3},
        Base.deepcopy_internal(c.ky, dict)::Vector{T},
        Base.deepcopy_internal(c.kz, dict)::Vector{T},
    )
    dict[c] = fresh
    return fresh
end

function _refresh_shock_cn_fourier!(c::_ShockCNFourier{T}, sh::PerpShock3D{T}) where {T}
    for (wavenumbers, L) in ((c.ky, sh.Ly), (c.kz, sh.Lz)), j in eachindex(wavenumbers)
        wavenumbers[j] = _shock_wavenumber(T, j, length(wavenumbers), L)
    end
    return c
end

# The derivative of the uncached method with the spectrum and plans of `cache`.
function _fourier_d!(out::_Arr3{T}, f::_Arr3{T}, ::T, d::Int, cache::_ShockCNFourier{T}) where {T}
    (; spectrum, forward, inverse, ky, kz) = cache
    d == 2 && return _spectral_derivative!(out, f, spectrum, forward[1], inverse[1], ky, d)
    return _spectral_derivative!(out, f, spectrum, forward[2], inverse[2], kz, d)
end

"""
    ShockCNWorkspace(sh, ps=ParticleSet{3,T}(0); memory=20)

Reusable CPU trial state and restarted GMRES storage for `step_shock3d!` with
`field_method=:cn`. Particle components must be ordinary `Vector`s, including
empty populations. Reuse with the same grid dimensions and precision; current
physical state and mutable parameters are copied at each step. Particle count
may change between calls. The workspace also holds one grid-sized complex
spectrum with four in-place FFT plans, reused by every CN operator application;
its multipliers are refreshed from `Ly`/`Lz` at each solve. `deepcopy` gives the
copy its own spectrum and plans. Workspace arrays must be independent of the
caller and of one another. They may change on failure and are not checkpoint
state. Use a separate workspace per concurrent task.
"""
struct ShockCNWorkspace{T<:Union{Float32,Float64},F<:_ShockCNFourier{T}}
    trial::PerpShock3D{T}
    particles::_ShockCNParticles{T}
    solver::_RestartedGMRES{T}
    rhs::Vector{T}
    guess::Vector{T}
    residual::Vector{T}
    fourier::F
end

_shock_cn_arrays(sh::PerpShock3D) = (
    sh.B...,
    sh.n,
    sh.u...,
    sh.pe,
    sh.E...,
    sh.J...,
    sh.Eind...,
    sh.k1...,
    sh.k2...,
    sh.k3...,
    sh.k4...,
    sh.Btmp...,
    sh.s,
    sh.wsum,
    sh.mx,
    sh.my,
    sh.mz,
)
_shock_cn_geometry(sh::PerpShock3D) = (sh.x, sh.y, sh.z, sh.sbp.H)

function _shock_cn_controls(::Type{T}, rtol, atol, maxiter) where {T}
    r = _require_finite_nonnegative_real("cn_rtol", rtol, T)
    a = _require_finite_nonnegative_real("cn_atol", atol, T)
    r < one(T) || throw(ArgumentError("cn_rtol must be below one"))
    r > zero(T) || a > zero(T) || throw(ArgumentError("at least one CN tolerance must be positive"))
    (_particle_stored_zero(rtol) || !_particle_stored_zero(r)) &&
        (_particle_stored_zero(atol) || !_particle_stored_zero(a)) ||
        throw(ArgumentError("nonzero CN tolerances must survive conversion"))
    return r, a, _require_positive_intlike("cn_maxiter", maxiter)
end

# The trial particles are resized and copied back, so the storage must allow both.
function _validate_shock_cn_particles(ps::ParticleSet{3,T}) where {T}
    ps isa _ShockCNParticles{T} ||
        throw(ArgumentError("CN requires ordinary CPU Vector particle storage"))
    _check_particle_storage_axes(ps)
    _particle_components_mightalias(ps, _particle_backing_mightalias) &&
        throw(ArgumentError("CN particle components must not share backing storage"))
    return nothing
end

# The trial and the solver both write before acceptance. Check all storage before
# even the first copy, including vectors that the particle push may shrink.
function _validate_shock_cn_workspace(sh, ps, ws::ShockCNWorkspace)
    _validate_shock_cn_particles(ps)
    dims = (sh.nx, sh.ny, sh.nz)
    cache, solver = ws.fourier, ws.solver
    size(cache.spectrum) == dims && length(cache.ky) == sh.ny && length(cache.kz) == sh.nz ||
        throw(DimensionMismatch("CN workspace grid dimensions differ"))
    arrays = AbstractArray[cache.spectrum, cache.ky, cache.kz, ws.guess, ws.rhs, ws.residual]
    for state in (sh, ws.trial)
        fields, geometry = _shock_cn_arrays(state), _shock_cn_geometry(state)
        all(a -> size(a) == dims, fields) &&
            state.sbp.n == sh.nx &&
            map(length, geometry) == (dims..., sh.nx) ||
            throw(DimensionMismatch("CN workspace grid dimensions differ"))
        append!(arrays, fields)
        append!(arrays, geometry)
    end
    n = 3length(sh.n)
    _validate_gmres_layout(solver, n; name = "CN GMRES")
    all(a -> length(a) == n, (ws.guess, ws.rhs, ws.residual, _gmres_vectors(solver)...)) ||
        throw(DimensionMismatch("CN solver vector lengths differ"))
    append!(arrays, _gmres_arrays(solver))
    append!(arrays, _particle_arrays(ps))
    append!(arrays, _particle_arrays(ws.particles))
    _particle_arrays_overlap(arrays) &&
        throw(ArgumentError("CN shock, particle and workspace arrays must be independent"))
    return nothing
end

function ShockCNWorkspace(
    sh::PerpShock3D{T},
    ps::ParticleSet{3,T} = ParticleSet{3,T}(0);
    memory::Integer = 20,
) where {T}
    _validate_shock_cn_particles(ps)
    m = _require_positive_intlike("CN memory", memory)
    n = 3length(sh.n)
    solver = _RestartedGMRES(T, n, m)
    fourier = _refresh_shock_cn_fourier!(_ShockCNFourier(T, size(sh.n)), sh)
    return ShockCNWorkspace{T,typeof(fourier)}(
        deepcopy(sh),
        deepcopy(ps),
        solver,
        zeros(T, n),
        zeros(T, n),
        zeros(T, n),
        fourier,
    )
end

function _copy_shock_cn_state!(dst::PerpShock3D{T}, src::PerpShock3D{T}) where {T}
    for (to, from) in zip(_shock_cn_arrays(dst), _shock_cn_arrays(src))
        copyto!(to, from)
    end
    for (to, from) in zip(_shock_cn_geometry(dst), _shock_cn_geometry(src))
        copyto!(to, from)
    end
    dst.sbp = SBP1D{T}(src.sbp.n, src.sbp.dx, dst.sbp.H)
    dst.nx, dst.ny, dst.nz = src.nx, src.ny, src.nz
    dst.Lx, dst.Ly, dst.Lz = src.Lx, src.Ly, src.Lz
    dst.dy, dst.dz = src.dy, src.dz
    dst.Te, dst.γe, dst.η = src.Te, src.γe, src.η
    dst.τ, dst.B0, dst.nfloor = src.τ, src.B0, src.nfloor
    return dst
end

function _copy_shock_cn_particles!(dst::_ShockCNParticles, src::_ShockCNParticles)
    n = length(src.weight)
    for (to, from) in zip((dst.x..., dst.v..., dst.weight), (src.x..., src.v..., src.weight))
        resize!(to, n)
        copyto!(to, from)
    end
    resize!(dst.id, n)
    resize!(dst.tag, n)
    copyto!(dst.id, src.id)
    copyto!(dst.tag, src.tag)
    dst.q, dst.m = src.q, src.m
    return dst
end

struct _ShockCNOperator{T<:Union{Float32,Float64},F<:_ShockCNFourier{T}}
    shock::PerpShock3D{T}
    half_dt::T
    fourier::F
end
Base.size(A::_ShockCNOperator) = (3length(A.shock.n), 3length(A.shock.n))
Base.eltype(::_ShockCNOperator{T}) where {T} = T

function LinearAlgebra.mul!(out::Vector{T}, A::_ShockCNOperator{T}, x::Vector{T}) where {T}
    sh = A.shock
    n = length(sh.n)
    for c = 1:3
        copyto!(sh.Btmp[c], 1, x, (c - 1) * n + 1, n)
    end
    _b_rhs3d!(sh.k2, sh.Btmp, sh, zero(T), A.fourier)
    @inbounds for c = 1:3, i = 1:n
        q = (c - 1) * n + i
        out[q] = x[q] - A.half_dt * sh.k2[c][i]
    end
    return out
end

function _cn_b3d!(
    sh::PerpShock3D{T},
    h::T,
    ws::ShockCNWorkspace{T},
    rtol::T,
    atol::T,
    maxiter::Int,
) where {T}
    n = length(sh.n)
    _refresh_shock_cn_fourier!(ws.fourier, sh)
    _b_rhs3d!(sh.k1, sh.B, sh, sh.B0, ws.fourier)
    half = h / 2
    @inbounds for c = 1:3, i = 1:n
        q = (c - 1) * n + i
        ws.guess[q] = sh.B[c][i]
        ws.rhs[q] = sh.B[c][i] + half * sh.k1[c][i]
    end
    # f(B)=L*B+b; the other half of the constant SAT forcing belongs in rhs.
    forcing = half * (sh.τ / sh.sbp.H[sh.nx]) * sh.B0
    @inbounds for k = 1:sh.nz, j = 1:sh.ny
        q = 2n + sh.nx + (j - 1) * sh.nx + (k - 1) * sh.nx * sh.ny
        ws.rhs[q] += forcing
    end
    # Storage is a CPU Vector{Float32/64}; use its scaled BLAS Euclidean norm
    # directly, including overflow/nonfinite handling checked below.
    rhsnorm = BLAS.nrm2(ws.rhs)
    tolerance = atol + rtol * rhsnorm
    isfinite(rhsnorm) && isfinite(tolerance) && all(isfinite, ws.guess) ||
        throw(ShockCNConvergenceError(T(Inf), tolerance, 0))
    A = _ShockCNOperator(sh, half, ws.fourier)
    # Test the initial state against the same true-residual contract, which avoids
    # unnecessary iteration for stationary/tiny steps.
    mul!(ws.residual, A, ws.guess)
    ws.residual .-= ws.rhs
    initial_residual = BLAS.nrm2(ws.residual)
    isfinite(initial_residual) || throw(ShockCNConvergenceError(initial_residual, tolerance, 0))
    initial_residual <= tolerance && return sh
    # Solve to a tighter estimated residual, then independently check the true
    # residual. Explicit B_old as the guess removes hidden restart history.
    solution = _gmres!(ws.solver, A, ws.rhs, ws.guess; atol = tolerance / 2, itmax = maxiter)
    mul!(ws.residual, A, solution)
    ws.residual .-= ws.rhs
    residual = BLAS.nrm2(ws.residual)
    isfinite(residual) && all(isfinite, solution) && residual <= tolerance ||
        throw(ShockCNConvergenceError(residual, tolerance, ws.solver.iterations))
    for c = 1:3
        copyto!(sh.B[c], 1, solution, (c - 1) * n + 1, n)
    end
    return sh
end
