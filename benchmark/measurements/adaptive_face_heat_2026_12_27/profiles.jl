# Measure fluxes from the actual changes of the leaf energies. The oracle
# uses analytic cell means and knows neither link indices nor their order.
module ReconstructedHeatProfiles
using HybridPlasmaPIC

const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const X = (1, 0, 0)
const LAW = (coefficient = X, reconstruction = :limited_linear)

function prepare(n, oblique)
    nz = oblique ? 2 : n
    marked = [(0, (i, j, k)) for i = 1:n÷2 for j = 1:n for k = 1:nz]
    mesh = CartesianAMRHierarchy((n, n, nz), (1.0, 1.0, nz / n), marked; periodic = true)
    density = map(mesh.lower, mesh.upper) do lo, hi
        y = (lo[2] + hi[2]) / 2
        transverse = min(y, 1 - y)
        oblique || return 1 + transverse
        # Near x=1/2 the normal part is u+u² for u=x-1/2. Reflect the
        # linear term at |u|=1/4 to keep the profile continuous and periodic.
        u = (lo[1] + hi[1] - 1) / 2
        width = hi[1] - lo[1]
        folded = abs(u) <= 1 // 4 ? u : sign(u) * (1 // 2 - abs(u))
        return 2 + folded + u^2 + width^2 / 12 + 4 * transverse
    end
    return mesh, density .* mesh.volumes
end

function sample(n, mesh, opening, oblique, limited)
    h = Q(1, n)
    dt = h^2 / 16
    law = limited ? LAW : X
    setup = @timed H._ayhym_heat_diffusion(mesh, dt, law, nothing)
    energy = copy(opening)
    step = @timed H._ayhym_diffuse_heat!(energy, setup.value, nothing, nothing)
    transfer = step.value
    @assert minimum(energy) > 0 && sum(energy) == sum(opening)
    @assert energy == opening + transfer && iszero(sum(transfer))
    change = maximum(abs, transfer ./ mesh.volumes)
    if oblique
        # On the last fine cell to the left of x=1/2, the other x face
        # brings in flux density -1+h. Subtract it to recover the interface
        # contribution from the signed change of energy.
        tiles = findall(x -> x[1] == 1 // 2, mesh.upper)
        flux = transfer[tiles] ./ (dt * (h / 2)^2) .+ (1 - h)
        exact = one(Q)
        mean_error = abs(sum(flux) / length(tiles) - exact)
        point_error = maximum(abs, flux .- exact)
        @assert mean_error == h / 3
        expected = limited ? (zero(Q), 2 + 2h / 3) : ((h - 1) / 3, (7 + h) / 3)
        @assert extrema(flux) == expected
        result = (; mean_error, point_error, range = extrema(flux))
    else
        # Both the interior and periodic faces separate coarse and fine leaves.
        @assert change == (limited ? zero(Q) : h / 24)
        result = (; change)
    end
    println((;
        n,
        oblique,
        limited,
        leaves = length(energy),
        result...,
        setup = setup.time,
        step = step.time,
        bytes = step.bytes,
        peak_bytes = Int(Sys.maxrss()),
    ))
    flush(stdout)
end

println((; VERSION, threads = Threads.nthreads(), cpu = Sys.CPU_NAME))
for oblique in (false, true)
    for n in (oblique ? (4, 8, 16) : (2, 4, 8))
        mesh, opening = prepare(n, oblique)
        for limited in (false, true)
            sample(n, mesh, opening, oblique, limited)
        end
    end
end
end
