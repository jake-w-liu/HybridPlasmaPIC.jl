# A transverse gradient tests the two-point face flux on a refined slab.
module TransverseHeat

using HybridPlasmaPIC
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

function trial(n, adaptive)
    refined = adaptive ? Tuple((0, (i, j, k)) for i = 1:n÷2 for j = 1:n for k = 1:n) : ()
    dt = 1 / (16 * n^2)
    mesh = CartesianAMRHierarchy((n, n, n), (1.0, 1.0, 1.0), refined; periodic = true)
    # Cell means equal centre samples because the kink is on a y face.
    # The physical flux -κ∇T vanishes in every direction, also at the kink.
    diffusivity = (1, 0, 0)
    temp(y) = 1 + min(y, 1 - y)
    density = [temp((a[2] + b[2]) / 2) for (a, b) in zip(mesh.lower, mesh.upper)]
    opening = density .* mesh.volumes
    diffusion = H._ayhym_heat_diffusion(mesh, dt, diffusivity, nothing)
    current = copy(opening)
    sample = @timed H._ayhym_diffuse_heat!(current, diffusion, nothing, nothing)
    @assert sum(current) == sum(opening) && minimum(current) > 0
    flux = Q[]
    for link in diffusion.stencil.links
        i, j = link.left, link.right
        mesh.addresses[i][1] == mesh.addresses[j][1] && continue
        transfer = link.exchange * (density[i] - density[j])
        push!(flux, abs(transfer / (Q(dt) * Q(1, 2n)^2)))
    end
    error = maximum(abs, (current .- opening) ./ mesh.volumes)
    println((;
        n,
        adaptive,
        leaves = length(mesh.volumes),
        tiles = length(flux),
        flux = unique(flux),
        error,
        sample.time,
        sample.bytes,
        peak_bytes = Int(Sys.maxrss()),
    ))
    flush(stdout)
    # Check the documented two-point formula independently. Its spurious
    # interface flux is the quantity being characterized in this experiment.
    if adaptive
        @assert length(flux) == 8n^2 && unique(flux) == [1 // 3]
        @assert error == 1 // (24n)
    else
        @assert isempty(flux) && iszero(error)
    end
    # Exercise a complete public step on the smallest pair. The reservoir
    # input is a density, whereas the stored heat is extensive.
    n == 2 || return nothing
    b = zeros(Float64, length(AdaptiveYeeTopology(mesh).faces))
    setup = @timed AdaptiveYeeHybridPIC(
        mesh,
        b,
        [],
        AdaptiveYeePathIonDensity(1);
        dt,
        electron_heat = density,
        electron_diffusivity = diffusivity,
        edge_atol = 0,
        face_atol = 0,
        position_atol = 0,
        velocity_atol = 0,
        max_iterations = 2,
        max_orbit_iterations = 1,
    )
    model = setup.value
    @assert adaptive_yee_hybrid_state(model).electron_heat.energy == opening
    step = @timed step!(model)
    state = adaptive_yee_hybrid_state(model)
    @assert state.magnetic == b && all(iszero, state.electric)
    @assert sum(state.electron_heat.energy) == sum(opening) && iszero(sum(state.electron_diffusion))
    @assert state.electron_heat.energy == opening + state.electron_diffusion
    actual = maximum(abs, state.electron_diffusion ./ mesh.volumes)
    @assert abs(actual - error) <= 128 // big(2)^106
    println((;
        n,
        adaptive,
        full_step_error = Float64(actual),
        setup = setup.time,
        setup_bytes = setup.bytes,
        step = step.time,
        step_bytes = step.bytes,
        compile = step.compile_time,
    ))
    flush(stdout)
    return nothing
end

println((;
    revision = readchomp(`git -C $(pkgdir(H)) rev-parse HEAD`),
    VERSION,
    threads = Threads.nthreads(),
    cpu = Sys.CPU_NAME,
))
for n in (2, 4, 8), adaptive in (false, true)
    trial(n, adaptive)
end
end
