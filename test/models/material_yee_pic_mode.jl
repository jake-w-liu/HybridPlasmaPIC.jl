# A neutral pair in a conducting cavity. See docs/MATERIAL_YEE_PIC.md for the
# reduction to a single oscillator. No production routines enter the reference.
using HybridPlasmaPIC, Test
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# Time 1/2 is before the first zero of E. Both E and B have substantial
# amplitudes there. The 3 x 3 grid has widths 1/2 and 1, so k² = 4 + 1.
const STOP = 1 / 2
const SHAPE = [Float64(i in 2:3 && j in 2:3) for i = 1:4, j = 1:4]
const CENTER = (3 / 4, 3 / 2)

# With c = 1 the proper z velocities are -b and b/4. The current density
# is v(b) + v(b/4), and each of the four nodes holds half that per unit time.
function relativistic_wave(steps)
    h = STOP / steps
    v(u) = u / sqrt(1 + u^2)
    function rate(y)
        e, b, _ = y
        current = v(b) + v(b / 4)
        return (-5b - current, e, current / 2)
    end
    y = (1.0, 0.0, 0.0)
    for _ = 1:steps
        k1 = rate(y)
        k2 = rate(y .+ h / 2 .* k1)
        k3 = rate(y .+ h / 2 .* k2)
        k4 = rate(y .+ h .* k3)
        y = y .+ h / 6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
    end
    return [y..., -v(y[2]), v(y[2] / 4)]
end

# In the nonrelativistic case ω² = 5 + 1 + 1/4. The coupled kick-drift-kick
# map has cos(phase) = 1 - (ω dt)^2 / 2 and the indicated magnetic amplitude.
# Taking dt = 0 gives the continuous-time solution on this same grid.
function linear_wave(dt)
    omega = 5 / 2
    z = omega * dt / 2
    phase = iszero(dt) ? omega * STOP : 2asin(z) * STOP / dt
    e = cos(phase)
    b = sqrt(1 - z^2) * sin(phase) / omega
    return [e, b, (1 - e) / 10, -b, b / 4]
end

function cavity(dt, relativistic)
    g = YeeGrid((3, 3), (1.5, 3.0))
    fields = YeeFields(g)
    fields.E[3] .= SHAPE
    species = map(((-1, 1), (1, 4))) do (q, m)
        ps = ParticleSet{2,Float64}(1; q, m)
        ps.x[1][1], ps.x[2][1] = CENTER
        ps.weight[1] = 2
        ps
    end
    model = MaterialYeePIC(g, collect(species); fields, dt, relativistic)
    substeps = round(Int, STOP / dt)
    state = material_yee_snapshot(step!(model; substeps))
    (; E, B) = state.fields
    e, b, j = E[3][2, 2], B[1][2, 3], Float64(state.current[3][2, 2])
    @test state.time == STOP
    @test E[3] == e * SHAPE
    @test B[1] == -b * diff(SHAPE; dims = 2)
    @test B[2] == 2b * diff(SHAPE; dims = 1)
    @test state.current[3] == state.current[3][2, 2] .* Int.(SHAPE)
    @test all(a -> all(iszero, a), (E[1], E[2], B[3], state.charge, state.current[1:2]...))
    for ps in state.species
        @test map(only, ps.x) == CENTER
        @test all(iszero, map(only, ps.v[1:2]))
    end
    return [e, b, j, only(state.species[1].v[3]), only(state.species[2].v[3])]
end

@testset "A bounded plasma mode converges in fields, current and both species" begin
    reference = relativistic_wave(256)
    # The two RK4 resolutions must agree to less than 1e-9, well below the
    # expected O(dt^2) errors being measured. Also check their energy integral.
    @test maximum(abs, reference - relativistic_wave(128)) < 1e-9
    e, b = reference[1:2]
    kinetic = (sqrt(1 + b^2) - 1) + 4 * (sqrt(1 + (b / 4)^2) - 1)
    @test abs(e^2 + 5b^2 + 2kinetic - 1) < 1e-9

    for relativistic in (false, true)
        target = relativistic ? reference : linear_wave(0.0)
        errors = map((1 / 16, 1 / 32, 1 / 64)) do dt
            actual = cavity(dt, relativistic)
            if !relativistic
                # Linear growth in the number of rounded stages of this stable mode.
                @test maximum(abs, actual - linear_wave(dt)) <= 64eps() * STOP / dt
            end
            error = abs.(actual - target)
            @test maximum(error) < (5dt / 2)^2
            error
        end
        # A symmetric second-order map has a fourth-order correction. Allow
        # 5% in the ratio with (ω dt)^2 < 0.025 at the coarsest resolution.
        for i = 1:2
            @test all(r -> 3.8 < r < 4.2, errors[i] ./ errors[i+1])
        end
    end
end
