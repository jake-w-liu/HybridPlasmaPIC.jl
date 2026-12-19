module YeeColdFaceDonorTests
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

const SPEEDS = (2, 1, 0, -1, -2, -1, 0, 1) .// 4

# Unit density and spacing. The x flow converges on node 3 and diverges from
# node 7. The fields start at zero, so the first half kick changes nothing.
function model(::Type{T}, speeds = SPEEDS; mobile = false, kwargs...) where {T}
    N = length(speeds)
    ions = if mobile
        ps = ParticleSet{1,T}(N; q = 1, m = 16)
        ps.x[1] .= 0:(N-1)
        (mobile_ions = [ps], ion_shape = YeeTriangularCloud(one(T)))
    else
        (;)
    end
    fluid = YeeColdElectronFluid(
        YeeGrid((N,), (T(N),); boundaries = (:periodic,));
        ion_charge = mobile ? zeros(T, N) : ones(T, N),
        electron_mass = one(T),
        c = T(1 // 8),
        ions...,
        kwargs...,
    )
    fluid.density .= one(T)
    fluid.momentum[1] .= T.(speeds)
    fluid.momentum[2] .= T.(1:N) ./ 8
    return init!(fluid)
end

public_state(fluid) = deepcopy((
    fluid.density,
    fluid.momentum,
    fluid.fields.E,
    fluid.fields.B,
    fluid.last_impulse,
    fluid.time[],
    fluid.step[],
    fluid.last_dt[],
    yee_cold_electron_diagnostics(fluid),
    fluid._ions === nothing ? nothing : [(p.x, p.v) for p in yee_fluid_ions(fluid)],
))

# Follow mass packets at unit density, mass and spacing. Face i sends its
# number flux from the upwind node and swaps equal packets between both nodes.
function packets(speeds, dt)
    N = length(speeds)
    inbox = [Tuple{Q,Int}[] for _ = 1:N]
    left = ones(Q, N)
    number = zeros(Q, N)
    top = dt * maximum(abs, speeds)
    for i = 1:N
        j = mod1(i + 1, N)
        shift = dt * (speeds[i] + speeds[j]) / 2
        swap = (top - abs(shift))^2 / (4top)
        number[i] = shift
        for (from, to, amount) in ((i, j, max(shift, 0) + swap), (j, i, max(-shift, 0) + swap))
            left[from] -= amount
            push!(inbox[to], (amount, from))
        end
    end
    foreach(i -> push!(inbox[i], (left[i], i)), 1:N)
    return inbox, number
end

@testset "Cold Yee face donor" begin
    @testset "sign change, continuity and mixing ($T)" for T in (Float32, Float64)
        dt = T(1 // 8)
        fluid = model(T)
        step!(fluid, dt)
        # One velocity per face gives dn/dt = -du/dx at both sign changes. A
        # split by nodal velocities would give 17/16 at node 3 and 1 at node 7.
        @test fluid.density == 1 .+ T[0, 1, 1, 1, 0, -1, -1, -1] ./ 32
        inbox, number = packets(SPEEDS, Q(dt))
        @test all(i -> Q(fluid.density[i]) == sum(first, inbox[i]), 1:8)
        # The electron charge is -1, so the current impulse is -number.
        @test Q.(fluid.last_impulse[1]) == -number
        receipt = yee_cold_electron_diagnostics(fluid)
        @test iszero(receipt.continuity_error) && iszero(receipt.gauss_error)

        velocity = (SPEEDS, (1:8) .// 8)
        loss = zero(Q)
        for i = 1:8
            mass = sum(first, inbox[i])
            for (c, u) in enumerate(velocity)
                mean = sum(p -> p[1] * u[p[2]], inbox[i]) / mass
                @test fluid._stage.advected[c][i] == T(mass * mean)
                loss += sum(p -> p[1] * (u[p[2]] - mean)^2, inbox[i]) / 2
            end
        end
        @test loss > 0
        # Each nodal loss is stored with a 128-bit significand.
        @test abs(receipt.last.transport_loss - loss) < Q(2)^-120
        work = receipt.last
        @test work.kinetic_change ==
              work.lorentz_work + work.kick_storage - work.transport_loss + work.transport_storage
    end

    # u = a cos(t) sin(z), x = z + a sin(t) sin(z), n = 1/(1 + a sin(t) cos(z))
    # solves the full equations. Velocity converges at x = pi and diverges at 0.
    @testset "pointwise convergence at both sign changes" begin
        a, duration = 0.25, 1.5
        errors = map((32, 64)) do N
            dx = 2pi / N
            fluid = YeeColdElectronFluid(
                YeeGrid((N,), (2pi,); boundaries = (:periodic,));
                ion_charge = ones(N),
                electron_mass = 1.0,
            )
            fluid.density .= 1.0
            fluid.momentum[1] .= a .* sin.(dx .* (0:(N-1)))
            init!(fluid)
            steps = ceil(Int, 2duration / dx)
            foreach(_ -> step!(fluid, duration / steps), 1:steps)
            s = a * sin(duration)
            exact = map(dx .* (0:(N-1))) do x
                z = x
                for _ = 1:60
                    z -= (z + s * sin(z) - x) / (1 + s * cos(z))
                end
                return 1 / (1 + s * cos(z))
            end
            @test yee_cold_electron_diagnostics(fluid).cumulative.transport_loss > 0
            return maximum(abs, fluid.density .- exact)
        end
        # First-order mixing displaces fluid that moved a*T by about a*T*dx.
        @test errors[2] < a * duration * 2pi / 64
        @test errors[1] / errors[2] > 1.8
    end

    # Node 2 sends h*u through its right face and swaps h*u/4 through the left
    # one, the largest possible loss 5h*u/4. The guard therefore sits at 4/5.
    @testset "strict mixing guard and rollback ($T)" for T in (Float32, Float64)
        limit = T(4 // 5)
        @test Q(limit) > 4 // 5
        accepted = model(T, prevfloat(limit) .* (-1, 1, 1, 1))
        step!(accepted, one(T))
        @test all(>(zero(T)), accepted.density)
        @test accepted.density[2] == T(1 - Q(prevfloat(limit)))
        @test yee_cold_electron_diagnostics(accepted).last.transport_loss > 0

        for (speeds, message) in (
            (limit .* (-1, 1, 1, 1), "cold-electron face mixing exhausts a node; reduce dt"),
            # These faces carry no net flux, but fluid would cross a whole cell.
            ((1, -1, 1, -1), "cold-electron donor transport requires dt*abs(u_x) < dx"),
        )
            rejected = model(T, speeds)
            before = public_state(rejected)
            @test_throws ArgumentError(message) step!(rejected, one(T))
            @test isequal(public_state(rejected), before)
            @test step!(rejected, T(1 // 2)) === rejected
        end
    end

    @testset "mobile ions and raw restart ($mobile)" for mobile in (false, true)
        T, dt = Float64, 1 / 8
        fluid = model(T; mobile)
        step!(fluid, dt)
        step!(fluid, dt)
        receipt = yee_cold_electron_diagnostics(fluid)
        @test receipt.last.transport_loss > 0
        # A few roundings of values below two.
        @test receipt.continuity_error < 8eps(T) && receipt.gauss_error < 32eps(T)
        state = H._checkpoint_state(fluid)
        policy =
            mobile ? :periodic_cloud_face_donor_cold_ions_v18 : :face_donor_boris_sourced_yee_v18
        @test (state.schema_version, state.integrator_policy) === (18, policy)

        restored = model(T; mobile)
        mktempdir() do dir
            path = joinpath(dir, "cold.jls")
            save_checkpoint(path, fluid)
            load_checkpoint!(restored, path)
        end
        @test isequal(public_state(restored), public_state(fluid))
        step!(fluid, dt)
        step!(restored, dt)
        @test isequal(public_state(restored), public_state(fluid))

        schema, retired =
            mobile ? (3, :periodic_cloud_cold_ions_v3) :
            (1, :conservative_donor_boris_sourced_yee_v1)
        old = merge(state, (schema_version = schema, integrator_policy = retired))
        before = public_state(restored)
        @test_throws ArgumentError(
            "cold-electron checkpoint schema $schema used the retired nodal donor flux; " *
            "restart from initial data",
        ) H._restore_checkpoint_state!(restored, old)
        @test isequal(public_state(restored), before)
        barotropic = model(T; mobile, pressure_coefficient = 1 / 8)
        @test H._checkpoint_state(barotropic).schema_version === (mobile ? 3 : 2)
    end
end

end
