struct _ImplicitHybridAdvectionInverse{S,W,T}
    state::S
    work::W
    magnetic_gain::T
    magnetic_active::Bool
    pressure_active::Bool
    pressure_includes_conduction::Bool
end

function _implicit_hybrid_preconditioner_scale(st, input, magnitude::T, gain::T) where {T}
    safe = SpectralOperators._fft_safe_magnitude(T, length(st.g.cbuf), gain)
    scale = SpectralOperators._fft_input_scale(magnitude, safe)
    if !isone(scale)
        any(a -> any(x -> !iszero(x) && iszero(x / scale), a), input) &&
            throw(_implicit_hybrid_failure(st, :hall_preconditioner_input))
    end
    return scale
end

function _implicit_hybrid_preconditioner_load!(st, hats, input, scale)
    g = st.g
    for c in eachindex(hats)
        SpectralOperators._copy_fft_input!(g.cbuf, input[c], scale)
        g.plan * g.cbuf
        all(isfinite, g.cbuf) || throw(_implicit_hybrid_failure(st, :hall_preconditioner_fft))
        copyto!(hats[c], g.cbuf)
    end
    return nothing
end

function _implicit_hybrid_preconditioner_store!(st, output, hats, scale)
    g = st.g
    for c in eachindex(hats)
        copyto!(g.cbuf, hats[c])
        g.iplan * g.cbuf
        all(isfinite, g.cbuf) || throw(_implicit_hybrid_failure(st, :hall_preconditioner_fft))
        SpectralOperators._store_fft_output!(output[c], g.cbuf, scale)
        all(isfinite, output[c]) || throw(_implicit_hybrid_failure(st, :hall_preconditioner_output))
    end
    return nothing
end

function _implicit_hybrid_preconditioner_mix!(hats, inverse)
    for j in eachindex(inverse)
        a = inverse[j]
        x, y, z = hats[1][j], hats[2][j], hats[3][j]
        hats[1][j] = a[1] * x + a[2] * y + a[3] * z
        hats[2][j] = a[4] * x + a[5] * y + a[6] * z
        hats[3][j] = a[7] * x + a[8] * y + a[9] * z
    end
    return nothing
end

# The flow u, limited to `cap` in the sum of all products with components of k, and u·k.
@inline function _implicit_hybrid_flow(number::N, k, flow, cap) where {N}
    width = +(map(x -> abs(number(x)), flow)...) * +(map(x -> number(abs(x)), k)...)
    u = map(x -> _implicit_hybrid_limited(number(x), width, number(cap)), flow)
    return u, _formula_dot(number, u, k)
end

# The magnetic Jacobian keeps the longitudinal row equal to identity. In the
# transverse plane its diagonal is z and its skew part is -[t×]. Its shear
# from the longitudinal input is -im*u_perp*k'. The exact inverse of the
# transverse row is (z*S + [t×])/(z²+|t|²), S = I-k*k'/|k|². The result holds
# the nine real parts row by row, then the nine imaginary ones.
function _implicit_hybrid_advective_mode(number::N, k, flow, guide, ohmic, cap) where {N}
    u, a = _implicit_hybrid_flow(number, k, flow, cap)
    t = _implicit_hybrid_hall_vector(number, k, guide, cap)
    kx, ky, kz = waves = map(number, k)
    xx, yy, zz = kx * kx, ky * ky, kz * kz
    k2 = xx + yy + zz
    xy, xz, yz = kx * ky / k2, kx * kz / k2, ky * kz / k2
    parallel = (xx / k2, xy, xz, xy, yy / k2, yz, xz, yz, zz / k2)
    # Unlike 1 - x²/k², these sums are exact zeros for a wave along an axis.
    transverse = ((yy + zz) / k2, -xy, -xz, -xy, (xx + zz) / k2, -yz, -xz, -yz, (xx + yy) / k2)
    damping = number(ohmic) * k2
    # z = c + im*a, and `den_re + im*den_im` is z² + |t|².
    c = number(1.0) + _implicit_hybrid_limited(damping, damping, number(cap))
    den_re = c * c - a * a + _formula_dot(number, t, t)
    den_im = c * a + c * a
    # When the imaginary part vanishes, the real part is at least one.
    den2 = den_re * den_re + den_im * den_im
    (tx, ty, tz), (ux, uy, uz) = t, u
    none = number(0.0)
    skew = (none, -tz, ty, tz, none, -tx, -ty, tx, none)
    turned = (ty * uz - tz * uy, tz * ux - tx * uz, tx * uy - ty * ux)
    across = ntuple(Val(3)) do row
        _formula_dot(number, ntuple(i -> transverse[3row-3+i], Val(3)), u)
    end
    # The shear has the real part -a*across and the imaginary part c*across + t×u, times k'.
    shear_re = map(x -> a * x, across)
    shear_im = map((x, y) -> c * x + y, across, turned)
    entries = ntuple(Val(9)) do j
        row, column = fld1(j, 3), mod1(j, 3)
        x = c * transverse[j] + skew[j] - shear_re[row] * waves[column]
        y = a * transverse[j] + shear_im[row] * waves[column]
        _implicit_hybrid_advective_entry(parallel[j], x, y, den_re, den_im, den2)
    end
    return (map(first, entries)..., map(last, entries)...)
end

# The parts of p + (x + im*y)/(den_re + im*den_im), where `den2` is the square of the divisor.
function _implicit_hybrid_advective_entry(p, x, y, den_re, den_im, den2)
    return p + (x * den_re + y * den_im) / den2, (y * den_re - x * den_im) / den2
end

# The inverse of the pressure row of one wave: its real and its imaginary part. Pressure advection
# uses the odd symbols k. The conductive row uses the full Laplacian, including pure Nyquist modes.
function _implicit_hybrid_pressure_mode(number::N, k, full, flow, conduction, cap) where {N}
    _, a = _implicit_hybrid_flow(number, k, flow, cap)
    damping = number(conduction) * _formula_dot(number, full, full)
    diagonal = number(1.0) + _implicit_hybrid_limited(damping, damping, number(cap))
    denominator = diagonal * diagonal + a * a
    return diagonal / denominator, -a / denominator
end

function _implicit_hybrid_conduction_axes(st)
    return map(st.g.kfull) do axis
        all(isfinite, axis) && iszero(first(axis)) ||
            throw(_implicit_hybrid_failure(st, :hall_preconditioner_symbol))
        n = length(axis)
        all(i -> abs(axis[i]) == abs(axis[n-i+2]), 2:n) ||
            throw(_implicit_hybrid_failure(st, :hall_preconditioner_symbol))
        return axis
    end
end

function _implicit_hybrid_advection_inverse(
    st::ImplicitHybridStepper{D,T},
    work::_ImplicitHybridAdvectionWorkspace{D,T},
) where {D,T}
    g, w = st.g, st.work
    # The base residual or accepted line search has already reconstructed this
    # midpoint.
    midpoint = w.midpoint
    Q = _exact_rational
    half = Q(w.h) / 2
    cells = length(midpoint.n)
    density = _exact_float_sum(midpoint.n)
    flow = map(u -> _PreparedRational(half * _exact_float_sum(u) / cells), midpoint.ui)
    guide = map(B -> _PreparedRational(half * _exact_float_sum(B) / density), midpoint.B)
    ohmic = _PreparedRational(half * Q(T(st.model.η)))
    closure = st.model.closure
    conduction = if w.conduction === nothing
        _PreparedRational(zero(Rational{BigInt}))
    else
        conductivity = if closure isa _FluxLimitedTransportClosure
            hottest = last(_temperature_extrema(midpoint.pe, midpoint.n))
            _flux_conductivity_upper(closure, hottest, T)
        else
            Q(w.conductivity)
        end
        internal = Q(_pressure_heat_gamma(T(closure.γ)))
        _PreparedRational(half * cells * internal * conductivity / density)
    end
    still = all(x -> iszero(x.exact), (flow..., ohmic))
    conducts = !iszero(conduction.exact)
    still && !conducts && all(B -> iszero(B.exact), guide) && return I
    axes_k = _implicit_hybrid_preconditioner_axes(st)
    # The cached conductivity is the larger eigenvalue for a field-aligned closure.
    axes_full = conducts ? _implicit_hybrid_conduction_axes(st) : axes_k
    cap, nearest = inv(sqrt(sqrt(eps(T)))), _boris_accuracy_mode()
    z = zero(Complex{T})
    o = one(Complex{T})
    identity = (o, z, z, z, o, z, z, z, o)
    order = LinearIndices(work.magnetic_inverse)
    has_pressure = !isempty(work.pressure_inverse)
    magnetic_active = pressure_active = false
    max_coefficient = one(T)
    for mode in CartesianIndices(work.magnetic_inverse)
        partner = CartesianIndex(ntuple(d -> mode[d] == 1 ? 1 : g.n[d] - mode[d] + 2, Val(D)))
        order[partner] < order[mode] && continue
        wave(axes) = ntuple(c -> c <= D ? axes[c][mode[c]] : zero(T), Val(3))
        k = wave(axes_k)
        magnetic = if all(iszero, k) || (still && _implicit_hybrid_crosses(guide, k))
            identity
        else
            parts = _round_each_once(T, nearest) do number
                _implicit_hybrid_advective_mode(number, k, flow, guide, ohmic, cap)
            end
            ntuple(j -> Complex{T}(parts[j], parts[j+9]), Val(9))
        end
        work.magnetic_inverse[mode] = magnetic
        work.magnetic_inverse[partner] = map(conj, magnetic)
        magnetic_active |= magnetic != identity
        for c in magnetic
            max_coefficient = max(max_coefficient, abs(real(c)), abs(imag(c)))
        end
        if has_pressure
            full = wave(axes_full)
            real_part, imaginary_part = _round_each_once(T, nearest) do number
                _implicit_hybrid_pressure_mode(number, k, full, flow, conduction, cap)
            end
            pressure = Complex{T}(real_part, imaginary_part)
            work.pressure_inverse[mode] = pressure
            work.pressure_inverse[partner] = conj(pressure)
            pressure_active |= pressure != o
        end
    end
    magnetic_active || pressure_active || return I
    # Each real/imaginary row has at most six products at this bound.
    gain = T(12) * max_coefficient
    isfinite(gain) || throw(_implicit_hybrid_failure(st, :hall_preconditioner_symbol))
    return _ImplicitHybridAdvectionInverse(
        st,
        work,
        gain,
        magnetic_active,
        pressure_active,
        conducts,
    )
end

function LinearAlgebra.mul!(
    out::Vector{T},
    N::_ImplicitHybridAdvectionInverse{<:ImplicitHybridStepper{D,T}},
    src::Vector{T},
) where {D,T}
    st, work = N.state, N.work
    g = st.g
    cells = length(work.magnetic_inverse)
    length(out) == length(src) == 3cells ||
        throw(DimensionMismatch("implicit hybrid advection inverse vector dimensions differ"))
    component(c) = ((c-1)*cells+1):(c*cells)
    copyto!(out, src)
    if N.magnetic_active
        input = ntuple(c -> reshape(view(src, component(c)), g.n), Val(3))
        magnitude = maximum(a -> maximum(abs, a), input)
        isfinite(magnitude) || throw(_implicit_hybrid_failure(st, :hall_preconditioner_input))
        if !all(a -> _implicit_hybrid_hall_odd_null(a, g.n), input)
            scale = _implicit_hybrid_preconditioner_scale(st, input, magnitude, N.magnetic_gain)
            hats = work.spectra
            _implicit_hybrid_preconditioner_load!(st, hats, input, scale)
            _implicit_hybrid_preconditioner_mix!(hats, work.magnetic_inverse)
            target = ntuple(c -> reshape(view(out, component(c)), g.n), Val(3))
            _implicit_hybrid_preconditioner_store!(st, target, hats, scale)
        end
    end
    return out
end

# Replace the pressure rows of `out`, which are the last ones.
_implicit_hybrid_pressure_inverse!(out, N, src) = out
function _implicit_hybrid_pressure_inverse!(
    out::Vector{T},
    N::_ImplicitHybridAdvectionInverse{<:ImplicitHybridStepper{D,T}},
    src::Vector{T},
) where {D,T}
    st, work = N.state, N.work
    g = st.g
    if N.pressure_active
        rows = (length(src)-length(work.pressure_inverse)+1):length(src)
        input = reshape(view(src, rows), g.n)
        magnitude = maximum(abs, input)
        isfinite(magnitude) || throw(_implicit_hybrid_failure(st, :hall_preconditioner_input))
        unchanged =
            N.pressure_includes_conduction ? all(==(first(input)), input) :
            _implicit_hybrid_hall_odd_null(input, g.n)
        if !unchanged
            scale = _implicit_hybrid_preconditioner_scale(st, (input,), magnitude, T(2))
            hat = work.spectra[1]
            _implicit_hybrid_preconditioner_load!(st, (hat,), (input,), scale)
            for j in eachindex(hat, work.pressure_inverse)
                hat[j] *= work.pressure_inverse[j]
            end
            target = reshape(view(out, rows), g.n)
            _implicit_hybrid_preconditioner_store!(st, (target,), (hat,), scale)
        end
    end
    return out
end

# The magnetic rows of the linearized equations while the ions keep their midpoint orbits. A change
# b of the field after the step changes the current in the midpoint by curl(b)/2, and with the
# electron velocity w the electric field by E = (b x w + curl(b) x B/n + eta*curl(b))/2. The rows
# are b + h*curl(E). The density n and the fields w and B belong to the midpoint of the last Newton
# iterate and differ from cell to cell. `resistance` is h*eta/2.
struct _ImplicitHybridMagneticRows{S,W,T}
    state::S
    work::W
    resistance::T
end

function _implicit_hybrid_magnetic_rows(st::ImplicitHybridStepper{D,T}, work) where {D,T}
    f, half = st.work.midpoint, st.work.h / 2
    electron_velocity!(work.flow, f.ui, f.J, f.n; nfloor = T(st.model.nfloor))
    for c = 1:3
        work.flow[c] .*= half
        work.guide[c] .= half .* (f.B[c] ./ f.n)
    end
    resistance = half * T(st.model.η)
    isfinite(resistance) && all(a -> all(isfinite, a), (work.flow..., work.guide...)) ||
        throw(_implicit_hybrid_failure(st, :hall_preconditioner_symbol))
    return _ImplicitHybridMagneticRows(st, work, resistance)
end
_implicit_hybrid_active(A::_ImplicitHybridMagneticRows) =
    !iszero(A.resistance) || any(a -> any(!iszero, a), (A.work.flow..., A.work.guide...))

function LinearAlgebra.mul!(
    out::Vector{T},
    A::_ImplicitHybridMagneticRows{<:ImplicitHybridStepper{D,T}},
    b::Vector{T},
) where {D,T}
    (; flow, guide, change, current, electric) = A.work
    g, cells = A.state.g, length(change[1])
    foreach((a, c) -> copyto!(a, 1, b, (c - 1) * cells + 1, cells), change, 1:3)
    curl!(current, change, g)
    for c = 1:3
        d, e = mod1(c + 1, 3), mod1(c + 2, 3)
        @. electric[c] =
            (change[d] * flow[e] - change[e] * flow[d]) +
            (current[d] * guide[e] - current[e] * guide[d]) +
            A.resistance * current[c]
    end
    curl!(change, electric, g)
    foreach((a, c) -> copyto!(out, (c - 1) * cells + 1, a, 1, cells), change, 1:3)
    out .+= b
    return out
end

# The inverse of all field rows. A short iteration solves the magnetic rows with their varying
# coefficients, and `uniform`, the exact inverse for the means of these coefficients, preconditions
# it. One product with the whole matrix moves every particle, but a step of this iteration needs
# only transforms of the mesh. It ends with a tenth of the residual, because a better solution did
# not save products: the ions, which it leaves out, then limit the gain.
const _IMPLICIT_HYBRID_FIELD_REST = 1 // 10
const _IMPLICIT_HYBRID_FIELD_STEPS = 8
struct _ImplicitHybridFieldInverse{S,A,U}
    state::S
    rows::A
    uniform::U
    first_magnetic::Int
end

# The Hall inverse belongs to the opening fields, so a step needs it only once.
function _implicit_hybrid_field_inverse(st::ImplicitHybridStepper, previous = I)
    (; hall, advection, magnetic) = st.work
    magnetic === nothing && return I
    rows = _implicit_hybrid_magnetic_rows(st, magnetic)
    uniform = if advection !== nothing
        _implicit_hybrid_advection_inverse(st, advection)
    elseif previous isa _ImplicitHybridFieldInverse
        previous.uniform
    elseif hall !== nothing
        _implicit_hybrid_hall_inverse(st, hall)
    else
        I
    end
    uniform === I && !_implicit_hybrid_active(rows) && return I
    return _ImplicitHybridFieldInverse(st, rows, uniform, 3length(st.work.Ep[1]) + 1)
end

function LinearAlgebra.mul!(
    out::Vector{T},
    N::_ImplicitHybridFieldInverse{<:ImplicitHybridStepper{D,T}},
    src::Vector{T},
) where {D,T}
    st = N.state
    length(out) == length(src) == length(st.work.z) ||
        throw(DimensionMismatch("implicit hybrid field inverse vector dimensions differ"))
    copyto!(out, src)
    _implicit_hybrid_pressure_inverse!(out, N.uniform, src)
    (; input, solver) = N.rows.work
    rows = N.first_magnetic:(N.first_magnetic+length(input)-1)
    magnitude = maximum(abs, view(src, rows))
    isfinite(magnitude) || throw(_implicit_hybrid_failure(st, :hall_preconditioner_input))
    iszero(magnitude) && return out
    gain = N.uniform isa _ImplicitHybridAdvectionInverse ? N.uniform.magnetic_gain : one(T)
    scale = _implicit_hybrid_preconditioner_scale(st, (view(src, rows),), magnitude, gain)
    input .= view(src, rows) ./ scale
    solution = try
        atol = T(_IMPLICIT_HYBRID_FIELD_REST) * BLAS.nrm2(input)
        _gmres!(solver, N.rows, input; N = N.uniform, atol, itmax = length(solver.V))
    catch err
        err isa ArgumentError || rethrow()
        cause = CapturedException(err, catch_backtrace())
        throw(_implicit_hybrid_failure(st, :hall_preconditioner_range, cause))
    end
    for (i, row) in enumerate(rows)
        value = solution[i] * scale
        isfinite(value) || throw(_implicit_hybrid_failure(st, :hall_preconditioner_output))
        out[row] = value
    end
    return out
end
# The particle rows stay as they are.
_gmres_fixed_rows!(out, ::_ImplicitHybridFieldInverse, x) = copyto!(out, x)

struct _ImplicitHybridChainInverse{S,T,F}
    state::S
    rotations::Vector{NTuple{9,T}}
    field::F
end

# The canonical Boris rotation applies v × t, with t = (q/m)*dtau*B/2.
# Its derivative in the opening velocity is the fixed-field Cayley rotation.
function _implicit_hybrid_chain_rotation(::Type{T}, t) where {T}
    tx, ty, tz = t
    t2 = sum(abs2, t)
    diagonal = 1 - t2
    denominator = 1 + t2
    numerators = (
        diagonal + 2tx^2,
        2 * (tx * ty + tz),
        2 * (tx * tz - ty),
        2 * (tx * ty - tz),
        diagonal + 2ty^2,
        2 * (ty * tz + tx),
        2 * (tx * tz + ty),
        2 * (ty * tz - tx),
        diagonal + 2tz^2,
    )
    return map(x -> _from_exact(T, x / denominator), numerators)
end

function _implicit_hybrid_chain_inverse(
    st::ImplicitHybridStepper{D,T},
    rotations::Vector{NTuple{9,T}},
    field,
) where {D,T}
    w, N = st.work, st.subcycles
    Q = _exact_rational
    half = Q(w.h / N) / 2
    gather_base, chain_base = 0, 0
    z, o = zero(T), one(T)
    identity = (o, z, z, z, o, z, z, z, o)
    for ps in w.old_species
        n = length(ps.weight)
        iszero(n) && continue
        factor = half * _boris_exact_factor(_validated_boris_factor(ps))
        previous_field = nothing
        previous_rotation = identity
        for k = 2:N, p in eachindex(ps.weight)
            slot = gather_base + (k - 1) * n + p
            row = chain_base + (k - 2) * n + p
            B = ntuple(d -> w.Bp[d][slot], Val(3))
            rotations[row] = if iszero(factor) || all(iszero, B)
                identity
            elseif isequal(B, previous_field)
                previous_rotation
            else
                t = map(b -> factor * Q(b), B)
                previous_field = B
                previous_rotation = _implicit_hybrid_chain_rotation(T, t)
            end
        end
        gather_base += N * n
        chain_base += (N - 1) * n
    end
    return _ImplicitHybridChainInverse(st, rotations, field)
end

function _implicit_pic_right_preconditioner(st::ImplicitHybridStepper, previous = I)
    field = _implicit_hybrid_field_inverse(
        st,
        previous isa _ImplicitHybridChainInverse ? previous.field : previous,
    )
    rotations = st.work.chain
    rotations === nothing && return field
    # The previous accepted residual owns Bp at entry. The preconditioner
    # caches only its rotations, since later finite-difference probes reuse Bp.
    return _implicit_hybrid_chain_inverse(st, rotations, field)
end

@inline function _implicit_hybrid_chain_row(st, rhs::T, a, b, c, x, y, z) where {T}
    value = rhs + (a * x + b * y + c * z)
    isfinite(value) && return value
    # The four terms can cancel even when a native partial sum overflows.
    Q = _exact_rational
    all(isfinite, (rhs, x, y, z)) ||
        throw(_implicit_hybrid_failure(st, :boris_chain_preconditioner_input))
    rounded = _from_exact(T, Q(rhs) + Q(a) * Q(x) + Q(b) * Q(y) + Q(c) * Q(z))
    isfinite(rounded) || throw(_implicit_hybrid_failure(st, :boris_chain_preconditioner_range))
    return rounded
end

function LinearAlgebra.mul!(
    out::Vector{T},
    inverse::_ImplicitHybridChainInverse{<:ImplicitHybridStepper{D,T}},
    src::Vector{T},
) where {D,T}
    st, field = inverse.state, inverse.field
    length(out) == length(src) == length(st.work.z) ||
        throw(DimensionMismatch("implicit hybrid Boris-chain inverse vector dimensions differ"))
    field === I ? copyto!(out, src) : mul!(out, field, src)
    return _implicit_hybrid_chain_rows!(out, inverse)
end
_gmres_fixed_rows!(out, inverse::_ImplicitHybridChainInverse, x) =
    _implicit_hybrid_chain_rows!(copyto!(out, x), inverse)

function _implicit_hybrid_chain_rows!(out, inverse::_ImplicitHybridChainInverse)
    st = inverse.state
    # The velocity scale in the normalized Jacobian cancels the residual
    # scale. Its frozen-field particle rows have unit diagonal and -R_k
    # on the previous substep. Field preconditioning leaves these rows intact.
    base, chain_base = 0, 0
    N = st.subcycles
    for ps in st.work.old_species
        n = length(ps.weight)
        iszero(n) && continue
        for k = 2:N, p in eachindex(ps.weight)
            row = base + 3 * (k - 1) * n + p
            previous = row - 3n
            x, y, z = out[previous], out[previous+n], out[previous+2n]
            R = inverse.rotations[chain_base+(k-2)*n+p]
            out[row] = _implicit_hybrid_chain_row(st, out[row], R[1], R[2], R[3], x, y, z)
            out[row+n] = _implicit_hybrid_chain_row(st, out[row+n], R[4], R[5], R[6], x, y, z)
            out[row+2n] = _implicit_hybrid_chain_row(st, out[row+2n], R[7], R[8], R[9], x, y, z)
        end
        base += 3 * N * n
        chain_base += (N - 1) * n
    end
    return out
end
