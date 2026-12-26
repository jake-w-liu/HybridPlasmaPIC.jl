# Closing cells are half a length unit wide. The velocity transverse to x can
# therefore carry a beam without introducing an electric force before collision.
const COLLISION_DT = 1 / 64
const COLLISION_SEED = 2026122601

function collision_rows(x, z, weight, species)
    q, m = species == 1 ? (-1 / 8, 1.0) : (1 / 4, 2.0)
    ps = ParticleSet{1,Float64}(length(x); q, m)
    ps.x[1] .= x
    ps.v[3] .= z
    ps.weight .= weight
    ps.id .= (2 .* ps.id) .- (2 - species)
    ps.tag .= species
    device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
    return ParticleSet{1,Float64}(
        map(device, ps.x),
        map(device, ps.v),
        device(ps.weight),
        device(ps.id),
        device(ps.tag),
        ps.q,
        ps.m,
    )
end

function collision_model(
    rows,
    n,
    channel,
    seed;
    shape = CIC(),
    self = 0.0,
    cross = 0.0,
    floor_speed = 1 / 8,
)
    law = (gcoeff = self, u_floor = floor_speed, seed = seed, weight_policy = :stochastic)
    if channel != :self
        pair = (species = (1, 2), pairing = channel, gcoeff = cross)
        law = merge(law, (cross = pair,))
    end
    return init!(
        cuda_electrostatic_stepper((n,), (n / 2,), rows; dt = COLLISION_DT, shape, coulomb = law),
    )
end

# Each patch is four cells away from the next patch. A deposit sees at
# most two markers of one species per node, including after the next step.
# Thus the reference continuation has no dependence on atomic sum order.
function collision_restart(channel, shape; empty = false)
    patches = ((2, 1), (1, 2), (2, 2), (1, 1), (2, 0), (0, 2), (1, 0), (0, 1))
    rows = map(1:2) do s
        x, z, w = Float64[], Float64[], Float64[]
        if !empty
            for (i, counts) in enumerate(patches), k = 1:counts[s]
                push!(x, 2(i - 1) + 1 / 4 + (2k - 3) / 32)
                push!(z, (s == 1 ? 1 : -1) * (k + i / 16) / 4)
                push!(w, s == 1 ? k : 5 - k)
            end
        end
        collision_rows(x, z, w, s)
    end
    if channel === :physical
        coulomb = (
            coulomb_log = [32.0 4.0; 4.0 16.0],
            epsilon0 = 1.0,
            weight_to_number = 2.0,
            u_floor = 1 / 8,
            seed = COLLISION_SEED,
            weight_policy = :stochastic,
        )
        return init!(
            cuda_electrostatic_stepper((32,), (16.0,), rows; dt = COLLISION_DT, shape, coulomb),
        )
    end
    return collision_model(rows, 32, channel, COLLISION_SEED; self = (3.0, 5.0), cross = 6.0, shape)
end

# The repeated row (species 2) has the larger mass and weight. Every
# species 1 partner starts at rest. The speed floor fixes angular variance
# throughout a chain since each accepted update contracts the relative speed.
function collision_chains(n, seed; small = 2, large = 5, self = 0.0, cross = 72.0, physical = false)
    center = ((1:n) .- 0.5) ./ 2
    speed = 1 .+ (0:(n-1)) ./ (2n)
    rows = [
        collision_rows(repeat(center; inner = large), 0, 1, 1),
        collision_rows(repeat(center; inner = small), repeat(speed; inner = small), 3, 2),
    ]
    if physical
        # With five unit weights, two triple weights and dx=1/2 the
        # initial self rates are 3 and 5 and the cross prefactor is 72.
        @assert (small, large, self, cross) == (2, 5, (3.0, 5.0), 72.0)
        coulomb = (
            coulomb_log = [3π/32 4π; 4π 5π/96],
            epsilon0 = 1.0,
            weight_to_number = 2.0^15,
            u_floor = 2.0,
            seed,
            weight_policy = :stochastic,
        )
        return init!(
            cuda_electrostatic_stepper(
                (n,),
                (n / 2,),
                rows;
                dt = COLLISION_DT,
                shape = TSC(),
                coulomb,
            ),
        )
    end
    return collision_model(rows, n, :reuse, seed; floor_speed = 2.0, shape = TSC(), self, cross)
end
