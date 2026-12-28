using HybridPlasmaPIC, Test, FFTW, LinearAlgebra
include(joinpath(@__DIR__, "..", "cuda_wave_controls_2026_12_27", "electrostatic.jl"))
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads()

# The cloud of any marker is a binomial distribution over D+1
# adjacent planes. At every crossing each coordinate shifts the
# left edge by the integer part of its displacement from the left node.
function cloud(D, m, j, x)
    y = 0.5 + x * m / 8
    a = floor(Int, y)
    return j + D * a, y - a
end
factor(D, r, f) = binomial(D, r) * f^r * (1 - f)^(D - r)
function acceleration!(a, x, D, m, rho, plan, back, spectrum)
    fill!(rho, 0)
    for j = 1:m
        cell, f = cloud(D, m, j, x[j])
        for r = 0:D
            rho[mod1(cell + r, m)] -= factor(D, r, f)
        end
    end
    mul!(spectrum, plan, rho)
    spectrum[1] = spectrum[end] = 0
    for r = 1:m÷2-1
        spectrum[r+1] *= -im / (D * r * (pi / 4))
    end
    mul!(rho, back, spectrum)
    for j = 1:m
        cell, f = cloud(D, m, j, x[j])
        u = 0.0
        for r = 0:D
            u -= factor(D, r, f) * rho[mod1(cell + r, m)]
        end
        a[j] = u
    end
end

function crossing(D, m; steps = STEPS)
    @assert iseven(m) && D in 1:3
    x = zeros(m)
    v = [speed(j, D, m) for j = 0:m-1]
    a = zeros(m)
    rho = zeros(m)
    plan = plan_rfft(rho)
    spectrum = plan * rho
    back = plan_irfft(spectrum, m)
    extent = 0.0
    for i = 1:steps
        @. v += a / (2steps)
        @. x += v / steps
        extent = max(extent, maximum(abs, x) * m / 8)
        acceleration!(a, x, D, m, rho, plan, back, spectrum)
        @. v += a / (2steps)
    end
    # At finite dt the continuum sheet in Verlet follows a single
    # oscillator. Measure its error separately from the original gate.
    phase = 2steps * asin(1 / (2steps))
    amp = sin(phase) / sqrt(1 - 1 / (4steps^2))
    pos = vel = space_x = space_v = 0.0
    shifts = 0
    for j = 1:m
        u = speed(j - 1, D, m)
        pos = max(pos, abs(x[j] - u * sin(1)))
        vel = max(vel, abs(v[j] - u * cos(1)))
        space_x = max(space_x, abs(x[j] - u * amp))
        space_v = max(space_v, abs(v[j] - u * cos(phase)))
        shifts += floor(Int, 0.5 + x[j] * m / 8) != 0
    end
    return (;
        x,
        v,
        extent,
        shifts,
        position = pos / AMPLITUDE,
        velocity = vel / AMPLITUDE,
        mesh_x = space_x / AMPLITUDE,
        mesh_v = space_v / AMPLITUDE,
    )
end
