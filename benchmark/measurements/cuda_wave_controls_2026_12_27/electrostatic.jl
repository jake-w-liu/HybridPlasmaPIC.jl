# One marker at each cell centre. All coordinates along a diagonal move
# together. The plane index j is the sum of the cell indices modulo m.
const AMPLITUDE = 1 / 16
const STEPS = 128
const MESHES = (8, 16, 32)
speed(j, D, m) = AMPLITUDE * cospi((2j + D) / m)

function electrons(::Val{D}, m, T) where {D}
    n = ntuple(_ -> m, D)
    ps = ParticleSet{D,T}(prod(n); q = -one(T), m = one(T))
    for (i, I) in enumerate(CartesianIndices(n))
        j = sum(Tuple(I)) - D
        for d = 1:D
            ps.x[d][i] = (I[d] - 0.5) * 8 / m
            ps.v[d][i] = speed(j, D, m)
        end
        ps.weight[i] = (8 / m)^D
        ps.id[i] = i
        ps.tag[i] = D
    end
    return ps
end

# The interpolant of a single Fourier exponential at fractional position y
# relative to the lower node. CIC uses that cell. TSC follows the nearest
# node and resolves the change of branch at the centre of the cell.
transfer(::CIC, y, z) = 1 + y * (z - 1)
function transfer(::TSC, y, z)
    upper = y >= 0.5
    a = upper ? y - 1 : y
    g = complex(1 + (0.25 + a^2) * (real(z) - 1), a * imag(z))
    return upper ? z * g : g
end

# Evaluate the tensor-product Fourier response directly at the particles.
# Only diagonal modes survive the translations within a plane. Pair +/-r
# and omit the DC and all-Nyquist modes, which exert no electric force.
function plane_solution(D, m, shape; steps = STEPS, amplitude = AMPLITUDE)
    modes = 1:(m÷2-1)
    z = cispi.(2 .* modes ./ m)
    phase = [cispi(2r * j / m) for j = 0:m-1, r in modes]
    g = zeros(ComplexF64, m)
    x = zeros(m)
    v = [amplitude * cospi((2j + D) / m) for j = 0:m-1]
    a = zeros(m)
    span = 0.0
    for _ = 1:steps
        v .+= a ./ (2steps)
        x .+= v ./ steps
        span = max(span, maximum(abs, x) * m / 8)
        span < 0.5 || error("particle left its initial cell")
        fill!(a, 0)
        for r in modes
            for j = 1:m
                g[j] = phase[j, r] * transfer(shape, 0.5 + x[j] * m / 8, z[r])^D
            end
            charge = -conj(sum(g)) / m
            field = -im * charge / (D * r * (pi / 4))
            a .-= 2 .* real.(field .* g)
        end
        v .+= a ./ (2steps)
    end
    return (; x, v, span)
end

function compare_planes(ps, m, reference)
    D = length(ps.x)
    position = velocity = discrete = 0.0
    for (p, I) in enumerate(CartesianIndices(ntuple(_ -> m, D))), d = 1:D
        j = mod(sum(Tuple(I)) - D, m)
        v0 = speed(j, D, m)
        u = Float64(ps.x[d][p]) - (I[d] - 0.5) * 8 / m
        v = Float64(ps.v[d][p])
        position = max(position, abs(u - v0 * sin(1)))
        velocity = max(velocity, abs(v - v0 * cos(1)))
        discrete = max(discrete, abs(u - reference.x[j+1]), abs(v - reference.v[j+1]))
    end
    return (;
        position = position / AMPLITUDE,
        velocity = velocity / AMPLITUDE,
        discrete = discrete / AMPLITUDE,
    )
end

orders(e) = log2.(e[1:end-1] ./ e[2:end])
