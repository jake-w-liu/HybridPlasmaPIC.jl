# Temporary: the iterates of the ion orbit that the refined adiabatic case refuses.
#
#   julia --threads=1 --project=. benchmark/adaptive_yee_orbit_probe.jl
using HybridPlasmaPIC
using Random: Xoshiro
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const LOG = Any[]

@eval H begin
    function _ayc_broyden(inverse, step, change)
        inverse === _AYC_IDENTITY && empty!($LOG)
        image = map(row -> _ayc_dot(row, change), inverse)
        scale = _ayc_dot(step, image)
        push!($LOG, (; step, change, scale))
        scale > 0 || return map(row -> map(x -> x / 2, row), _AYC_IDENTITY)
        missed = map(-, step, image)
        left = ntuple(j -> sum(i -> step[i] * inverse[i][j], 1:3), Val(3))
        return map((row, m) -> map((x, l) -> x + m * l / scale, row, left), inverse, missed)
    end
end

function probe(name, scaled, dt)
    mesh = CartesianAMRHierarchy((2, 2, 2), (1.0, 1.0, 1.0), ((0, (1, 1, 1)),); periodic = true)
    coupling = AdaptiveYeeCoupling(mesh)
    topology = coupling.topology
    magnetic = map(topology.faces) do face
        area = prod(face.upper[d] - face.lower[d] for d = 1:3 if d != face.axis)
        Q((1.0, face.lower[1] < 0.5 ? 0.25 : -0.25, 0.0)[face.axis]) * area
    end
    rng = Xoshiro(1)
    ions = map(Iterators.product(1:4, CartesianIndices((2, 2, 2)))) do (_, cell)
        position = ntuple(d -> (cell[d] - 1 + rand(rng)) / 2, 3)
        velocity = ntuple(_ -> 0.25 * randn(rng), 3)
        (; position, velocity, charge = 0.125, mass = 0.125)
    end
    volumes = zeros(Q, length(topology.vertices))
    H._ayhy_each_nodal_volume((leaf, node, weight) -> volumes[node] += weight, coupling)
    println((; name, dt, volumes = extrema(Float64, volumes)))
    entropy = [Q(8 + mod(i, 8), 4) * (scaled ? 8v : 1) for (i, v) in enumerate(volumes)]
    operator = AdaptiveYeeHallInduction{Float64}(coupling)
    for outer in (1, 2, 3, 4, 60)
        empty!(LOG)
        try
            result = adaptive_yee_hybrid_step(
                operator,
                coupling,
                magnetic,
                vec(ions),
                AdaptiveYeePathIonDensity(4),
                dt;
                electron_entropy = entropy,
                edge_atol = 1e-8,
                face_atol = 1e-8,
                position_atol = 1e-12,
                velocity_atol = 1e-12,
                max_iterations = outer,
                max_orbit_iterations = 60,
            )
            fastest = maximum(ion -> maximum(abs, ion.velocity), result.ions)
            println((; outer, result.receipt.iterations, fastest, field = maximum(abs, result.electric)))
            break
        catch err
            println((; outer, error = sprint(showerror, err), iterates = length(LOG)))
            if occursin("orbit did not", sprint(showerror, err))
                foreach(println, first(LOG, 6))
                println("...")
                foreach(println, last(LOG, 6))
                break
            end
        end
    end
    flush(stdout)
end

for (name, scaled) in ((:equal_tracer, false), (:by_volume, true)), dt in (1 / 64, 1 / 256)
    probe(name, scaled, dt)
end
