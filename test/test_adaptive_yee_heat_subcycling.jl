using HybridPlasmaPIC
using Test

# Exact references for level-local electron heat substeps in the adaptive Yee
# hybrid model. The hierarchy is a periodic 3×3×3 base of unit cubes. One
# interior cell is refined into eight leaves of width 1/2. The references
# rebuild the two-point face conductance directly from the face and seam
# records. They then apply closed-form two-level time stepping, either as
# dense matrix products or with per-face clipping, independently of the
# production tick loop.

_ayhs_mesh(refinements = ()) =
    CartesianAMRHierarchy((3, 3, 3), (3.0, 3.0, 3.0), refinements; periodic = true)

_ayhs_refined_mesh() = _ayhs_mesh(((0, (2, 2, 2)),))

# Distinct exact densities in [0, 10/3], including zero-energy leaves.
_ayhs_density(mesh) = [Rational{BigInt}(mod(7i, 11), 3) for i in eachindex(mesh.addresses)]

# Full-step face conductance X = 2 h κ A / (w_l + w_r) and cap h F A.
function _ayhs_face_links(mesh, dt, kappa, cap)
    h = Rational{BigInt}(dt)
    links = []
    for face in Iterators.flatten((mesh.faces, mesh.seams))
        l, r = face.left, face.right
        (iszero(l) || iszero(r) || l == r) && continue
        d = face.axis
        width = (mesh.upper[l][d] - mesh.lower[l][d]) + (mesh.upper[r][d] - mesh.lower[r][d])
        g = 2 * h * kappa * face.area / width
        limit = cap === nothing ? nothing : h * Rational{BigInt}(cap) * face.area
        push!(links, (left = l, right = r, g = g, limit = limit))
    end
    return links
end

function _ayhs_conductance(mesh, links)
    n = length(mesh.addresses)
    G = zeros(Rational{BigInt}, n, n)
    for link in links
        G[link.left, link.right] += link.g
        G[link.right, link.left] += link.g
    end
    return G
end

# (L u)_i with L = G - Diag(rowsum G).
_ayhs_apply(G, u) = [sum(G[i, j] * (u[j] - u[i]) for j in axes(G, 2)) for i in axes(G, 1)]

# Coarse leaves (level 0) take one substep and fine leaves (level 1) take two:
#   w    = u_F + ½ V_F⁻¹ (L_FF u_F + L_FC u_C)
#   u_F' = w + ½ V_F⁻¹ (L_FF w + L_FC u_C)
#   u_C' = u_C + V_C⁻¹ (L_CC u_C + ½ L_CF (u_F + w))
function _ayhs_dense_two_level(mesh, G, u)
    V = mesh.volumes
    fine = [first(address) == 1 for address in mesh.addresses]
    a = _ayhs_apply(G, u)
    w = [fine[i] ? u[i] + a[i] / (2 * V[i]) : u[i] for i in eachindex(u)]
    b = _ayhs_apply(G, w)
    v = [fine[i] ? (u[i] + w[i]) / 2 : u[i] for i in eachindex(u)]
    c = _ayhs_apply(G, v)
    return [
        fine[i] ? V[i] * (w[i] + b[i] / (2 * V[i])) : V[i] * (u[i] + c[i] / V[i]) for
        i in eachindex(u)
    ]
end

function _ayhs_amount(link, substeps, held)
    amount = link.g / substeps * (held[link.left] - held[link.right])
    link.limit === nothing && return amount
    bound = link.limit / substeps
    return clamp(amount, -bound, bound)
end

# The same two-level schedule written per face, so that the face cap can
# clip each substep transfer to h F A / m_face.
function _ayhs_link_two_level(mesh, links, u)
    V = mesh.volumes
    fine = [first(address) == 1 for address in mesh.addresses]
    n = length(u)
    first_half = zeros(Rational{BigInt}, n)
    for link in links
        substeps = fine[link.left] || fine[link.right] ? 2 : 1
        amount = _ayhs_amount(link, substeps, u)
        first_half[link.left] -= amount
        first_half[link.right] += amount
    end
    w = [fine[i] ? u[i] + first_half[i] / V[i] : u[i] for i = 1:n]
    second_half = zeros(Rational{BigInt}, n)
    for link in links
        fine[link.left] || fine[link.right] || continue
        amount = _ayhs_amount(link, 2, w)
        second_half[link.left] -= amount
        second_half[link.right] += amount
    end
    return [
        fine[i] ? V[i] * w[i] + second_half[i] : V[i] * u[i] + first_half[i] + second_half[i] for
        i = 1:n
    ]
end

function _ayhs_run(diffusion, energy)
    updated = copy(energy)
    transfer = HybridPlasmaPIC._ayhym_diffuse_heat!(updated, diffusion, nothing, nothing)
    return updated, transfer
end

_ayhs_in_range(energy, volumes, u) =
    all(i -> minimum(u) <= energy[i] / volumes[i] <= maximum(u), eachindex(energy))

@testset "adaptive Yee diffusion substep policy" begin
    policy = HybridPlasmaPIC._ayhym_heat_substep_policy
    @test policy(nothing) === nothing
    @test policy(1) === nothing
    @test policy((base = 1, per_level = false)) === nothing
    @test policy(:level) === (base = 1, per_level = true)
    @test policy(4) === (base = 4, per_level = false)
    @test policy(big(3)) === (base = 3, per_level = false)
    @test policy((per_level = true, base = 2)) === (base = 2, per_level = true)
    @test policy((base = 1, per_level = true)) === (base = 1, per_level = true)
    for bad in (
        0,
        -1,
        true,
        false,
        :foo,
        2.0,
        (base = 2,),
        (base = 2, per_level = true, extra = 1),
        (base = 0, per_level = true),
        (base = true, per_level = false),
        (base = 2, per_level = 1),
        (base = big(2)^70, per_level = false),
    )
        @test_throws ArgumentError policy(bad)
    end
end

@testset "adaptive Yee level-local heat substeps match a two-level oracle" begin
    mesh = _ayhs_refined_mesh()
    levels = map(first, mesh.addresses)
    @test sort!(unique(levels)) == [0, 1]
    @test count(==(1), levels) == 8
    V = mesh.volumes
    u = _ayhs_density(mesh)
    energy = V .* u
    dt = 1 // 12
    level = HybridPlasmaPIC._ayhym_heat_substep_policy(:level)

    # Fine leaves have exchange 5h/2 against volume 1/8. The single pass
    # needs h ≤ 1/20, two fine substeps need h ≤ 1/10.
    @test_throws "positivity limit" HybridPlasmaPIC._ayhym_heat_diffusion(mesh, dt, 1, nothing)
    diffusion = HybridPlasmaPIC._ayhym_heat_diffusion(mesh, dt, 1, nothing; substeps = level)
    schedule = diffusion.substeps
    @test schedule.policy === level
    @test schedule.counts == [l == 1 ? 2 : 1 for l in levels]
    @test schedule.ticks == 2
    @test schedule.link_counts == [
        max(schedule.counts[link.left], schedule.counts[link.right]) for
        link in diffusion.stencil.links
    ]
    @test first.(schedule.leaf_groups) == [1, 2]
    @test sort!(vcat(last.(schedule.leaf_groups)...)) == collect(eachindex(V))

    links = _ayhs_face_links(mesh, dt, 1, nothing)
    expected = _ayhs_dense_two_level(mesh, _ayhs_conductance(mesh, links), u)
    @test _ayhs_link_two_level(mesh, links, u) == expected
    updated, transfer = _ayhs_run(diffusion, energy)
    @test updated == expected
    @test updated == energy + transfer
    @test iszero(sum(transfer))
    @test _ayhs_in_range(updated, V, u)
    @test energy == V .* u

    # Per-leaf face diffusivity uses the series form and gives the same
    # conductance for a uniform profile.
    regional = HybridPlasmaPIC._ayhym_heat_diffusion(
        mesh,
        dt,
        fill(1, length(V)),
        nothing;
        substeps = level,
    )
    @test regional.stencil.diffusivity isa HybridPlasmaPIC._AYHYMHeatRegions
    @test first(_ayhs_run(regional, energy)) == expected

    # The face cap clips each substep transfer to h F A / m_face.
    cap = HybridPlasmaPIC._ayhym_heat_flux_cap(1)
    capped = HybridPlasmaPIC._ayhym_heat_diffusion(mesh, dt, 1, cap; substeps = level)
    capped_expected = _ayhs_link_two_level(mesh, _ayhs_face_links(mesh, dt, 1, cap), u)
    capped_updated, capped_transfer = _ayhs_run(capped, energy)
    @test capped_updated == capped_expected
    @test iszero(sum(capped_transfer))
    @test _ayhs_in_range(capped_updated, V, u)

    # With F = 1/100 every face with a density difference (at least 1/3)
    # saturates. A coarse leaf with only coarse faces then receives
    # sign(u_j - u_i) h F A from each face in its single substep.
    tiny = HybridPlasmaPIC._ayhym_heat_flux_cap(1 // 100)
    saturated = HybridPlasmaPIC._ayhym_heat_diffusion(mesh, dt, 1, tiny; substeps = level)
    tiny_links = _ayhs_face_links(mesh, dt, 1, tiny)
    saturated_updated, saturated_transfer = _ayhs_run(saturated, energy)
    @test saturated_updated == _ayhs_link_two_level(mesh, tiny_links, u)
    fine = [first(address) == 1 for address in mesh.addresses]
    touches(link, i) = link.left == i || link.right == i
    interior = [
        i for i in eachindex(V) if !fine[i] && all(
            link -> !touches(link, i) || !(fine[link.left] || fine[link.right]),
            tiny_links,
        )
    ]
    @test length(interior) == 20
    for i in interior
        received = sum(
            sign(u[link.left == i ? link.right : link.left] - u[i]) * link.limit for
            link in tiny_links if touches(link, i)
        )
        @test saturated_transfer[i] == received
    end

    # Uniform heat has no transfer.
    uniform = fill(Rational{BigInt}(5, 3), length(V))
    uniform_updated, uniform_transfer = _ayhs_run(diffusion, V .* uniform)
    @test all(iszero, uniform_transfer)
    @test uniform_updated == V .* uniform
end

@testset "adaptive Yee heat substep positivity bound" begin
    mesh = _ayhs_refined_mesh()
    V = mesh.volumes
    u = _ayhs_density(mesh)
    level = HybridPlasmaPIC._ayhym_heat_substep_policy(:level)
    edge = HybridPlasmaPIC._ayhym_heat_diffusion(mesh, 1 // 10, 1, nothing; substeps = level)
    edge_links = _ayhs_face_links(mesh, 1 // 10, 1, nothing)
    edge_updated, edge_transfer = _ayhs_run(edge, V .* u)
    @test edge_updated == _ayhs_dense_two_level(mesh, _ayhs_conductance(mesh, edge_links), u)
    @test iszero(sum(edge_transfer))
    @test _ayhs_in_range(edge_updated, V, u)
    @test_throws "positivity limit per substep" HybridPlasmaPIC._ayhym_heat_diffusion(
        mesh,
        101 // 1000,
        1,
        nothing;
        substeps = level,
    )

    # Zero, all-zero and omitted diffusivity cannot carry substeps.
    for diffusivity in (0, (0, 0, 0), zeros(Int, length(V)), nothing)
        @test_throws "nonzero electron diffusivity" HybridPlasmaPIC._ayhym_heat_diffusion(
            mesh,
            1 // 12,
            diffusivity,
            nothing;
            substeps = level,
        )
    end
    @test HybridPlasmaPIC._ayhym_heat_diffusion(mesh, 1 // 12, nothing, nothing) === nothing
end

@testset "adaptive Yee uniform heat substeps repeat the single pass" begin
    mesh = _ayhs_refined_mesh()
    V = mesh.volumes
    energy = V .* _ayhs_density(mesh)
    four = HybridPlasmaPIC._ayhym_heat_substep_policy(4)
    @test four === (base = 4, per_level = false)
    for cap in (nothing, HybridPlasmaPIC._ayhym_heat_flux_cap(1 // 2))
        @test_throws ArgumentError HybridPlasmaPIC._ayhym_heat_diffusion(mesh, 1 // 6, 1, cap)
        subcycled = HybridPlasmaPIC._ayhym_heat_diffusion(mesh, 1 // 6, 1, cap; substeps = four)
        @test subcycled.substeps.counts == fill(4, length(V))
        @test subcycled.substeps.ticks == 4
        single = HybridPlasmaPIC._ayhym_heat_diffusion(mesh, 1 // 24, 1, cap)
        @test single.substeps === nothing
        updated, transfer = _ayhs_run(subcycled, energy)
        reference = copy(energy)
        total = zeros(Rational{BigInt}, length(V))
        for _ = 1:4
            increment = HybridPlasmaPIC._ayhym_diffuse_heat!(reference, single, nothing, nothing)
            total .+= increment
        end
        @test updated == reference
        @test transfer == total
    end
end

@testset "adaptive Yee level substeps on one level equal the single pass" begin
    flat = _ayhs_mesh()
    V = flat.volumes
    energy = V .* _ayhs_density(flat)
    level = HybridPlasmaPIC._ayhym_heat_substep_policy(:level)
    for diffusivity in (1, (1, 2, 0))
        subcycled = HybridPlasmaPIC._ayhym_heat_diffusion(
            flat,
            1 // 8,
            diffusivity,
            nothing;
            substeps = level,
        )
        @test subcycled.substeps.counts == fill(1, length(V))
        @test subcycled.substeps.ticks == 1
        single = HybridPlasmaPIC._ayhym_heat_diffusion(flat, 1 // 8, diffusivity, nothing)
        @test _ayhs_run(subcycled, energy) == _ayhs_run(single, energy)
    end

    # Counts are relative to the coarsest leaf level of each hierarchy.
    refinements = Tuple((0, (i, j, k)) for i = 1:3 for j = 1:3 for k = 1:3)
    uniform_fine = _ayhs_mesh(refinements)
    @test all(address -> first(address) == 1, uniform_fine.addresses)
    fine_level = HybridPlasmaPIC._ayhym_heat_diffusion(
        uniform_fine,
        1 // 32,
        1,
        nothing;
        substeps = level,
    )
    @test fine_level.substeps.counts == fill(1, length(uniform_fine.addresses))
end

@testset "adaptive Yee heat substeps rebuild on a new hierarchy" begin
    flat = _ayhs_mesh()
    mesh = _ayhs_refined_mesh()
    level = HybridPlasmaPIC._ayhym_heat_substep_policy(:level)
    on_flat = HybridPlasmaPIC._ayhym_heat_diffusion(flat, 1 // 12, 1, nothing; substeps = level)
    @test on_flat.substeps.counts == fill(1, length(flat.addresses))
    rebuilt = HybridPlasmaPIC._ayhym_rebuild_heat_diffusion(mesh, 1 // 12, on_flat)
    direct = HybridPlasmaPIC._ayhym_heat_diffusion(mesh, 1 // 12, 1, nothing; substeps = level)
    @test rebuilt.substeps.policy === level
    @test rebuilt.substeps.counts == direct.substeps.counts
    @test rebuilt.substeps.link_counts == direct.substeps.link_counts
    @test rebuilt.stencil.links == direct.stencil.links
    single = HybridPlasmaPIC._ayhym_heat_diffusion(flat, 1 // 12, 1, nothing)
    @test_throws "positivity limit" HybridPlasmaPIC._ayhym_rebuild_heat_diffusion(
        mesh,
        1 // 12,
        single,
    )
end

@testset "adaptive Yee subcycled diffusion checkpoint records" begin
    mesh = _ayhs_refined_mesh()
    level = HybridPlasmaPIC._ayhym_heat_substep_policy(:level)
    cap = HybridPlasmaPIC._ayhym_heat_flux_cap(1)
    subcycled = HybridPlasmaPIC._ayhym_heat_diffusion(mesh, 1 // 12, 1, cap; substeps = level)
    uncapped = HybridPlasmaPIC._ayhym_heat_diffusion(mesh, 1 // 12, 1, nothing; substeps = level)
    single = HybridPlasmaPIC._ayhym_heat_diffusion(mesh, 1 // 24, 1, cap)
    prescribed = fill(one(Rational{BigInt}), length(mesh.addresses))
    path = AdaptiveYeePathIonDensity(1)
    format = HybridPlasmaPIC._ayhym_checkpoint_format
    regrid_format = HybridPlasmaPIC._ayhym_regrid_format
    # These diffusion branches return before reading the Hall operator.
    @test format(nothing, prescribed, true, subcycled, nothing) ==
          (45, :periodic_subcycled_electron_diffusion_prescribed_density_v1)
    @test format(nothing, path, true, subcycled, nothing) ==
          (46, :periodic_subcycled_electron_diffusion_path_density_v1)
    @test regrid_format(nothing, true, subcycled, nothing) ==
          (47, :periodic_subcycled_electron_diffusion_completed_remesh_v1)
    @test format(nothing, prescribed, true, single, nothing) ==
          (19, :periodic_limited_electron_diffusion_prescribed_density_v1)
    @test regrid_format(nothing, true, single, nothing) ==
          (21, :periodic_limited_electron_diffusion_completed_remesh_v1)

    coupling = AdaptiveYeeCoupling(mesh)
    operator = AdaptiveYeeHallInduction{Float64}(coupling)
    controls = (max_iterations = 1,)
    configuration(diffusion) = HybridPlasmaPIC._ayhym_configuration(
        operator,
        coupling,
        prescribed,
        1 / 12,
        controls;
        heating = true,
        diffusion,
    )
    with_cap, without_cap, legacy = map(configuration, (subcycled, uncapped, single))
    @test keys(legacy)[(end-2):end] ==
          (:electron_heat_policy, :electron_diffusivity, :electron_heat_flux_cap)
    @test keys(with_cap) == (keys(legacy)..., :electron_diffusion_substeps)
    @test keys(without_cap)[(end-2):end] ==
          (:electron_heat_policy, :electron_diffusivity, :electron_diffusion_substeps)
    @test with_cap.electron_diffusion_substeps === (base = 1, per_level = true)
    @test with_cap.electron_heat_flux_cap == legacy.electron_heat_flux_cap
end

@testset "adaptive Yee hybrid constructor admits only face-law substeps" begin
    mesh = _ayhs_refined_mesh()
    build(; kwargs...) = AdaptiveYeeHybridPIC(
        mesh,
        Rational{BigInt}[],
        [],
        1;
        dt = 1 / 12,
        edge_atol = 0,
        face_atol = 0,
        position_atol = 0,
        velocity_atol = 0,
        max_iterations = 1,
        max_orbit_iterations = 1,
        electron_heat = 0,
        kwargs...,
    )
    tensor = (tensor = ((1, 0, 0), (0, 1, 0), (0, 0, 1)), displacement = 1 // 2)
    spitzer = (reference_temperature = 1, reference_diffusivity = 1, maximum_diffusivity = 2)
    aligned = (parallel_diffusivity = 1, displacement = 1 // 2)
    for law in (tensor, spitzer, aligned)
        @test_throws "fixed face diffusivity" build(
            electron_diffusivity = law,
            electron_diffusion_substeps = :level,
        )
    end
    @test_throws "positive Int" build(electron_diffusivity = 1, electron_diffusion_substeps = 0)
    @test_throws "integer, :level" build(
        electron_diffusivity = 1,
        electron_diffusion_substeps = true,
    )
end
