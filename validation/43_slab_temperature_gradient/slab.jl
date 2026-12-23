# The slab of reference.jl in SlabGyrokineticPIC, started from a calculated mode.
using FFTW, HybridPlasmaPIC

# `positions`, `speeds` and `moments` make rows of markers, each with `rows` markers along y and
# z. One marker for each cell along y and z keeps an undisturbed row free of any mode.
const _GRADIENT_BASE = (
    cells = (16, 8, 8),
    positions = 48,
    speeds = 32,
    moments = 6,
    rows = (8, 8),
    angles = 8,
    steps = 30,
    duration = 180.0,
    amplitude = 1e-5,
)

# Rows at the same places add up the errors of their spacing. Offsets from a Kronecker sequence,
# with the powers of the root of r^4 = r + 1 as constants, spread the rows evenly.
const _GRADIENT_SPREAD = 1.2207440846057596

function _gradient_markers(setting, mode)
    (; positions, speeds, moments, rows, amplitude) = setting
    (; equations, ω, potential) = mode
    lengths, r = _GRADIENT.lengths, _GRADIENT_SPREAD
    s, ws = _speed_rule(speeds)
    u, wu = _laguerre_rule(moments)
    ions = GyrocentreSet{Float64}(positions * speeds * moments * prod(rows))
    scale, marker, row = prod(lengths) / (positions * prod(rows)), 0, 0
    for i = 1:positions, j = 1:speeds, l = 1:moments
        along_x = mod(1 / 2 + ((j - 1) * moments + l - 1) / r, 1)
        along_y, along_z = mod(1 / 2 + row / r^2, 1), mod(1 / 2 + row / r^3, 1)
        row += 1
        x = (i - 1 + along_x) * lengths[1] / positions
        point = _gradient_point(equations, x, u[l])
        ψ = sum(_gradient_wave(equations, point) .* potential)
        change = amplitude * ψ * _gradient_response(equations, ω, point, s[j])
        for a = 1:rows[1], b = 1:rows[2]
            marker += 1
            y = (a - 1 + along_y) * lengths[2] / rows[1]
            z = (b - 1 + along_z) * lengths[3] / rows[2]
            ions.X[1][marker], ions.X[2][marker], ions.X[3][marker] = x, y, z
            ions.vpar[marker], ions.mu[marker] = s[j] * sqrt(point.T), u[l] * point.T
            wave = real(change * cis(equations.ky * y + equations.kz * z))
            ions.weight[marker] = scale * ws[j] * wu[l] * (1 + wave)
        end
    end
    return ions
end

# The harmonics along x of the mode exp(i(ky*y + kz*z)), without the shortest one.
function _gradient_harmonics(st)
    n = size(st.phi)
    spectrum = fft(st.phi) .* 2 ./ length(st.phi)
    top = n[1] ÷ 2 - 1
    return [spectrum[mod(m, n[1])+1, 2, 2] for m = (-top):top]
end

# The field energy of everything that varies along y or z.
function _gradient_wave_energy(st)
    spectrum = fft(st.phi) ./ length(st.phi)
    wavenumbers = map((n, L) -> fftfreq(n, n) .* (2π / L), size(st.phi), _GRADIENT.lengths)
    total = 0.0
    for I in CartesianIndices(spectrum)
        kx, ky, kz = getindex.(wavenumbers, Tuple(I))
        iszero(ky) && iszero(kz) && continue
        total += (kx^2 + ky^2 + 1 / _GRADIENT.Te) * abs2(spectrum[I]) / 2
    end
    return total * prod(_GRADIENT.lengths)
end

# Twice the mean of the heat flux times sin(k0*x), from the paths over two steps.
function _gradient_heat_flux(ions, energy, position, before, dt)
    L, k0 = _GRADIENT.lengths[1], 2π / _GRADIENT.lengths[1]
    total = 0.0
    for p in eachindex(ions.weight)
        displacement = rem(ions.X[1][p] - before[p], L, RoundNearest)
        total += ions.weight[p] * energy[p] * sin(k0 * position[p]) * displacement
    end
    return 2 * total / (2 * dt * prod(_GRADIENT.lengths))
end

function _gradient_history(setting, mode)
    (; cells, angles, steps, duration) = setting
    start = time()
    ions = _gradient_markers(setting, mode)
    species, dt = [ions], duration / steps
    grid = FourierGrid(cells, _GRADIENT.lengths)
    st = SlabGyrokineticPIC(grid, species; B0 = 1, Te = _GRADIENT.Te, nring = angles)
    init!(st, species)
    opening = slab_gyrokinetic_diagnostics(st, species)
    harmonics, flux = [_gradient_harmonics(st)], [NaN]
    kinetic() = @. ions.vpar^2 / 2 + ions.mu
    before, position, energy = copy(ions.X[1]), copy(ions.X[1]), kinetic()
    for step = 1:steps
        step!(st, species, dt)
        push!(harmonics, _gradient_harmonics(st))
        step > 1 && push!(flux, _gradient_heat_flux(ions, energy, position, before, dt))
        before, position, energy = position, copy(ions.X[1]), kinetic()
    end
    push!(flux, NaN)
    closing = slab_gyrokinetic_diagnostics(st, species)
    wave_energy = _gradient_wave_energy(st)
    cost = (; markers = nparticles(ions), seconds = time() - start, memory = Sys.maxrss() / 2^20)
    return (; times = dt .* (0:steps), harmonics, flux, opening, closing, wave_energy, cost)
end

# The amplitudes of the mode and of its mirror image, whose frequency is -conj(ω). A line through
# the logarithm of the first one gives the frequency. The run starts from the calculated mode, so
# there is no transient to leave out.
function _gradient_fit((; times, harmonics, flux), mode)
    mirror = conj.(reverse(mode.potential))
    basis = hcat(mode.potential, mirror)
    amplitudes = map(a -> basis \ a, harmonics)
    rest = map((a, c) -> norm(a - basis * c) / norm(a), harmonics, amplitudes)
    amplitude = first.(amplitudes)
    phase = cumsum([angle(amplitude[1]); angle.(amplitude[2:end] ./ amplitude[1:(end-1)])])
    line = hcat(ones(length(times)), times)
    growth = (line\log.(abs.(amplitude)))[2]
    frequency = -(line\phase)[2]
    inside = findall(isfinite, flux)
    mean_flux = sum(i -> flux[i] / abs2(amplitude[i]), inside) / length(inside)
    shares = map(c -> abs(c[2] / c[1]), amplitudes)
    return (; ω = complex(frequency, growth), flux = mean_flux, amplitude, mirror = shares, rest)
end
