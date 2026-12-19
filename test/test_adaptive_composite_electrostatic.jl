using Test
using LinearAlgebra
using HybridPlasmaPIC

# Small independent dense references are test-only. Production uses the tree and
# matrix-free operator; these references never call its assembly/cloud kernels.
function _ace_ref_constraints(mesh)
    D, R = length(mesh.L), length(mesh.vertices)
    vertices = [Float64.(v) for v in mesh.vertices]
    lookup = Dict(v => i for (i, v) in enumerate(vertices))
    bits = vec([Tuple(I) .- 1 for I in CartesianIndices(ntuple(_ -> 2, D))])
    C = zeros(R, R)
    hanging = Int[]
    for (v, x) in enumerate(vertices)
        incident = [
            k for k in eachindex(mesh.addresses) if
            all(d -> Float64(mesh.lower[k][d]) <= x[d] <= Float64(mesh.upper[k][d]), 1:D) &&
            any(d -> x[d] != Float64(mesh.lower[k][d]) && x[d] != Float64(mesh.upper[k][d]), 1:D)
        ]
        isempty(incident) && continue
        push!(hanging, v)
        k = first(sort(incident; by = j -> mesh.addresses[j]))
        lo, hi = Float64.(mesh.lower[k]), Float64.(mesh.upper[k])
        for bit in bits
            coordinate = ntuple(d -> bit[d] == 0 ? lo[d] : hi[d], D)
            C[v, lookup[coordinate]] += prod(
                d ->
                    bit[d] == 0 ? (hi[d] - x[d]) / (hi[d] - lo[d]) :
                    (x[d] - lo[d]) / (hi[d] - lo[d]),
                1:D,
            )
        end
    end
    masters = setdiff(collect(1:R), hanging)
    P = zeros(R, length(masters))
    P[masters, :] = Matrix{Float64}(I, length(masters), length(masters))
    isempty(hanging) || (
        P[hanging, :] =
            (Matrix{Float64}(I, length(hanging), length(hanging)) - C[hanging, hanging]) \
            C[hanging, masters]
    )
    free = [
        i for (i, v) in enumerate(masters) if all(d -> 0 < vertices[v][d] < Float64(mesh.L[d]), 1:D)
    ]
    return P, masters, free, bits, lookup
end
function _ace_ref_integral(x, a, lo, hi, f; knots = ())
    first, last = max(lo, x - a), min(hi, x + a)
    first < last || return 0.0
    breaks = sort(
        unique(vcat([first, last], [v for v in (x - a, x, x + a, knots...) if first < v < last])),
    )
    value = 0.0
    for i = 1:length(breaks)-1
        l, u = breaks[i], breaks[i+1]
        for sign in (-1, 1)
            y = (l + u) / 2 + sign * (u - l) / (2sqrt(3.0))
            density = max(0.0, 1 - abs((y - x) / a)) / a
            value += (u - l) / 2 * density * f(y)
        end
    end
    return value
end
function _ace_ref_moment(x, a, lo, hi, bit, L; tails = true)
    lower = tails && lo == 0 ? min(lo, x - a) : lo
    upper = tails && hi == L ? max(hi, x + a) : hi
    return _ace_ref_integral(
        x,
        a,
        lower,
        upper,
        y -> begin
            point = clamp(y, 0.0, L)
            bit == 0 ? (hi - point) / (hi - lo) : (point - lo) / (hi - lo)
        end;
        knots = (0.0, L, lo, hi),
    )
end
function _ace_ref_field(mesh, species, clouds, background)
    D = length(mesh.L)
    P, masters, free, bits, lookup = _ace_ref_constraints(mesh)
    K = zeros(length(masters), length(masters))
    rawsource = zeros(length(mesh.vertices))
    for k in eachindex(mesh.addresses)
        lo, hi = Float64.(mesh.lower[k]), Float64.(mesh.upper[k])
        widths = hi .- lo
        ids = [lookup[ntuple(d -> bit[d] == 0 ? lo[d] : hi[d], D)] for bit in bits]
        for quadrature in Iterators.product(ntuple(_ -> (-1, 1), D)...)
            xi = ntuple(d -> (1 + quadrature[d] / sqrt(3.0)) / 2, D)
            gradients = zeros(length(bits), D)
            for (a, bit) in enumerate(bits)
                N = prod(d -> bit[d] == 0 ? 1 - xi[d] : xi[d], 1:D)
                rawsource[ids[a]] += Float64(background) * prod(widths) * N / (2^D)
                for d = 1:D
                    gradients[a, d] =
                        (bit[d] == 0 ? -1 : 1) / widths[d] *
                        prod(j -> j == d ? 1.0 : (bit[j] == 0 ? 1 - xi[j] : xi[j]), 1:D)
                end
            end
            globalgrad = transpose(P[ids, :]) * gradients
            K .+= (prod(widths) / (2^D)) .* (globalgrad * transpose(globalgrad))
        end
        for ps in species, p in eachindex(ps.weight), (a, bit) in enumerate(bits)
            moment = prod(
                d -> _ace_ref_moment(
                    Float64(ps.x[d][p]),
                    Float64(clouds[d].half_width),
                    lo[d],
                    hi[d],
                    bit[d],
                    Float64(mesh.L[d]),
                ),
                1:D,
            )
            rawsource[ids[a]] += Float64(ps.q) * Float64(ps.weight[p]) * moment
        end
    end
    source = transpose(P) * rawsource
    potential = K[free, free] \ source[free]
    return (
        K = K,
        source = source,
        phi = potential,
        P = P,
        masters = masters,
        free = free,
        bits = bits,
        lookup = lookup,
    )
end
function _ace_ref_force(mesh, reference, phi, ps, p, clouds)
    D = length(mesh.L)
    u = zeros(length(reference.masters))
    u[reference.free] = Float64.(phi)
    raw = reference.P * u
    E = zeros(3)
    for k in eachindex(mesh.addresses)
        lo, hi = Float64.(mesh.lower[k]), Float64.(mesh.upper[k])
        for bit in reference.bits
            id = reference.lookup[ntuple(d -> bit[d] == 0 ? lo[d] : hi[d], D)]
            for d = 1:D
                mass = _ace_ref_integral(
                    Float64(ps.x[d][p]),
                    Float64(clouds[d].half_width),
                    lo[d],
                    hi[d],
                    _ -> 1.0,
                )
                derivative = (bit[d] == 0 ? -1 : 1) * mass / (hi[d] - lo[d])
                for j = 1:D
                    j == d && continue
                    derivative *= _ace_ref_moment(
                        Float64(ps.x[j][p]),
                        Float64(clouds[j].half_width),
                        lo[j],
                        hi[j],
                        bit[j],
                        Float64(mesh.L[j]);
                        tails = false,
                    )
                end
                E[d] -= raw[id] * derivative
            end
        end
    end
    return E
end
_ace_test_value(x) = x
_ace_test_value(x::Tuple) = map(_ace_test_value, x)
_ace_test_value(x::NamedTuple) = NamedTuple{keys(x)}(map(_ace_test_value, values(x)))
_ace_test_value(x::AbstractArray) = map(_ace_test_value, x)
function _ace_test_value(
    x::Union{
        AdaptiveCompositeESSolveReport,
        AdaptiveCompositeESStepReport,
        AdaptiveCompositeESRegridReport,
        HybridPlasmaPIC._AdaptiveCompositeCrossing,
        HybridPlasmaPIC._PeriodicCompositeTransport,
    },
)
    return NamedTuple{fieldnames(typeof(x))}(
        ntuple(i -> _ace_test_value(getfield(x, i)), fieldcount(typeof(x))),
    )
end
_ace_test_snapshot(st, species) = _ace_test_value(HybridPlasmaPIC._checkpoint_state(st, species))
# Float64 half kick v + (h/2)(q/m)E with an independent reference force, rounded to T.
_ace_half_kick(::Type{T}, v, h, ps, E) where {T} =
    T(Float64(v) + Float64(h) / 2 * Float64(ps.q) / Float64(ps.m) * E)
function _ace_test_population(::Val{D}, ::Type{T}; first_count = 1) where {D,T}
    a, b, tracer, empty = ParticleSet{D,T}(first_count; q = T(1), m = T(2)),
    ParticleSet{D,T}(1; q = T(-0.75), m = T(1.5)),
    ParticleSet{D,T}(1; q = T(0.5), m = T(1)),
    ParticleSet{D,T}(0)
    for p in eachindex(a.weight), d = 1:D
        a.x[d][p] = T((2.75, 3.25, 2.5)[d])
        a.v[d][p] = T((0.125, 0.1875, 0.0625)[d])
        a.weight[p] = T(1.25)
    end
    for d = 1:D
        b.x[d][1], b.v[d][1] = T((0.25, 0.375, 0.5)[d]), T(0.03125)
        tracer.x[d][1], tracer.v[d][1] = T((1.5, 4.75, 2.25)[d]), T(0.0625)
    end
    b.weight[1], tracer.weight[1] = T(0.625), zero(T)
    D == 2 && fill!(a.v[3], T(0.25))
    return [a, b, tracer, empty]
end
@testset "Adaptive Cartesian composite electrostatic essentials" begin
    # Float64 only: the tree, exact-rational solve and transport are generic in T;
    # the mixed Float32/Float64 clouds below keep the mixed-precision cloud path.
    H, T = HybridPlasmaPIC, Float64
    for D in (2, 3)
        @testset "D=$D $T" begin
            base = CartesianAMRHierarchy(ntuple(_ -> 3, D), ntuple(_ -> T(6), D))
            fine = CartesianAMRHierarchy(base.nbase, base.L, ((0, ntuple(_ -> 2, D)),))
            @test length(fine.addresses) == 3^D + 2^D - 1
            @test sum(fine.volumes) == 6^D
            @test_throws ArgumentError CartesianAMRHierarchy(
                base.nbase,
                base.L,
                ((0, ntuple(_ -> 2, D)), (1, ntuple(_ -> 3, D))),
            )
            if D == 3
                specs = Tuple{Int,NTuple{D,Int}}[]
                for I in CartesianIndices(base.nbase)
                    push!(specs, (0, Tuple(I)))
                end
                push!(specs, (1, ntuple(_ -> 3, D)))
                deeper = CartesianAMRHierarchy(base.nbase, base.L, specs)
                @test maximum(first, deeper.addresses) == 2
                @test sum(deeper.volumes) == 6^D
                @test all(row -> sum(last, row) == 1, deeper.rows)
            end
            clouds = ntuple(
                d ->
                    d == 2 ? YeeTriangularCloud(Float32(0.5)) :
                    YeeTriangularCloud(Float64(d == 1 ? 0.625 : 0.375)),
                D,
            )
            species = _ace_test_population(Val(D), T)
            st = AdaptiveCompositeElectrostaticPIC(
                fine,
                species;
                clouds,
                background_charge = T(0.03125),
                rtol = T(16) * eps(T),
            )
            init!(st, species)
            reference = _ace_ref_field(fine, species, clouds, st.background_charge)
            @test fine.masters == reference.masters && fine.free == reference.free
            actualP = zeros(length(fine.vertices), length(fine.masters))
            for i in eachindex(fine.rows), (j, c) in fine.rows[i]
                actualP[i, j] = Float64(c)
            end
            @test isapprox(actualP, reference.P; rtol = 1e-13, atol = 1e-13)
            diagnostic = composite_electrostatic_diagnostics(st, species)
            @test isapprox(
                Float64.(diagnostic.nodal_source),
                reference.source;
                rtol = 2e-12,
                atol = 2e-12,
            )
            @test isapprox(Float64.(st.phi), reference.phi; rtol = 4096eps(T), atol = 4096eps(T))
            @test diagnostic.inventory.particle == 1 * T(1.25) - T(0.75) * T(0.625)
            @test !iszero(diagnostic.inventory.tail)
            @test diagnostic.inventory.inside + diagnostic.inventory.tail ==
                  diagnostic.inventory.particle
            @test iszero(diagnostic.accounting_defect)
            u = zeros(length(fine.masters))
            u[fine.free] = Float64.(st.phi)
            @test isapprox(
                Float64(diagnostic.field_energy),
                dot(u, reference.K * u) / 2;
                rtol = 2e-12,
                atol = 2e-12,
            )
            raw = H._acq_raw_potential(fine, st.phi)
            forces = [
                _ace_ref_force(fine, reference, st.phi, ps, p, clouds) for ps in species for
                p in eachindex(ps.weight)
            ]
            for (row, ps) in enumerate(species), p in eachindex(ps.weight)
                expected = _ace_ref_force(fine, reference, st.phi, ps, p, clouds)
                actual =
                    H._acc_gather(fine, raw, ntuple(d -> H._exact_rational(ps.x[d][p]), D), clouds)
                @test isapprox(Float64.(collect(actual)), expected; rtol = 2e-11, atol = 2e-11)
            end
            @test all(isfinite, composite_electric_field(st, ntuple(_ -> zero(T), D)))
            if D == 2
                origin = st.initial_energy
                regrid!(st, species, base)
                regrid!(st, species, fine)
                @test st.step == 0 && st._history === nothing && st.initial_energy == origin
                @test iszero(st.physical_defect) &&
                      iszero(composite_electrostatic_diagnostics(st, species).accounting_defect)
                wideclouds = ntuple(_ -> YeeTriangularCloud(Float64(9)), D)
                wideparticles = _ace_test_population(Val(D), T)
                wide = AdaptiveCompositeElectrostaticPIC(
                    base,
                    wideparticles;
                    clouds = wideclouds,
                    rtol = T(16) * eps(T),
                )
                init!(wide, wideparticles)
                wideref = _ace_ref_field(base, wideparticles, wideclouds, wide.background_charge)
                @test isapprox(
                    Float64.(composite_electrostatic_diagnostics(wide, wideparticles).nodal_source),
                    wideref.source;
                    rtol = 2e-12,
                    atol = 2e-12,
                )
            end
            before = _ace_test_snapshot(st, species)
            mktempdir() do dir
                path = joinpath(dir, "initialized.run")
                archive_run(path, st, species; rng_seed = 0)
                load_archive!(st, species, path)
                @test isequal(_ace_test_snapshot(st, species), before)
            end
            @test step!(st, species, -zero(T)) === st
            @test isequal(_ace_test_snapshot(st, species), before)
            @test regrid!(st, species, fine) === st
            @test isequal(_ace_test_snapshot(st, species), before)
            h = T(1 / 32)
            oldx, oldv = [map(copy, ps.x) for ps in species], [map(copy, ps.v) for ps in species]
            vhalf = NTuple{3,T}[]
            cursor = 0
            for ps in species, p in eachindex(ps.weight)
                cursor += 1
                kick = c -> _ace_half_kick(T, ps.v[c][p], h, ps, forces[cursor][c])
                push!(vhalf, ntuple(kick, 3))
            end
            step!(st, species, h)
            endref = _ace_ref_field(fine, species, clouds, st.background_charge)
            @test isapprox(Float64.(st.phi), endref.phi; rtol = 4096eps(T), atol = 4096eps(T))
            cursor = 0
            for (s, ps) in enumerate(species), p in eachindex(ps.weight)
                cursor += 1
                endforce = _ace_ref_force(fine, endref, st.phi, ps, p, clouds)
                for d = 1:D
                    @test isapprox(
                        ps.x[d][p],
                        T(oldx[s][d][p] + h * vhalf[cursor][d]);
                        rtol = 64eps(T),
                        atol = 64eps(T),
                    )
                    @test ps.x[d][p] != oldx[s][d][p]
                end
                for c = 1:3
                    expected = _ace_half_kick(T, vhalf[cursor][c], h, ps, endforce[c])
                    @test isapprox(ps.v[c][p], expected; rtol = 64eps(T), atol = 64eps(T))
                end
            end
            if D == 2
                @test species[1].v[3][1] == oldv[1][3][1]
            end
            r = st._state.step_report
            @test r.total_defect == r.field_defect + r.kick_defect + r.trajectory_defect
            @test !iszero(r.trajectory_defect)
            @test_throws ArgumentError step!(st, species, T(1000))
            saved_step = H._checkpoint_state(st, species)
            stepped = _ace_test_value(saved_step)
            if D == 2
                # The shifted interval has the right duration and ending count,
                # but the first physical step must begin at its epoch origin.
                receipt = saved_step.current.last_step_report
                R = typeof(receipt)
                fields = NamedTuple{fieldnames(R)}(ntuple(i -> getfield(receipt, i), fieldcount(R)))
                shifted = R(values(merge(fields, (time_before = h, time_after = 2h)))...)
                corrupt = merge(
                    saved_step,
                    (time = 2h, current = merge(saved_step.current, (last_step_report = shifted,))),
                )
                @test_throws ArgumentError("adaptive composite last step interval is invalid") (H._restore_checkpoint_state!(
                    st,
                    species,
                    corrupt,
                ))
                @test isequal(_ace_test_snapshot(st, species), stepped)
            end
            mktempdir() do dir
                path = joinpath(dir, "physical-step.chk")
                save_checkpoint(path, st, species)
                load_checkpoint!(st, species, path)
                @test isequal(_ace_test_snapshot(st, species), stepped)
            end
            @test_throws ArgumentError step!(st, species, -h)
            @test isequal(_ace_test_snapshot(st, species), stepped)
            regrid!(st, species, base)
            @test !iszero(st.last_regrid_report.mesh_work)
            history = _ace_test_value(st._history)
            regrid!(st, species, fine)
            @test isequal(_ace_test_value(st._history), history)
            @test st._history.state.refinements == fine.refinements
            @test iszero(composite_electrostatic_diagnostics(st, species).accounting_defect)
            saved = _ace_test_snapshot(st, species)
            original = H._checkpoint_state(st, species)
            aliased = merge(original, (current = merge(original.current, (phi = st.phi,)),))
            @test_throws ArgumentError H._restore_checkpoint_state!(st, species, aliased)
            @test_throws ArgumentError H._restore_checkpoint_state!(
                st,
                species,
                merge(original, (mesh_work = original.mesh_work + 1,)),
            )
            @test isequal(_ace_test_snapshot(st, species), saved)
            mktempdir() do dir
                rawpath, archivepath = joinpath(dir, "amr.chk"), joinpath(dir, "amr.run")
                save_checkpoint(rawpath, st, species)
                archive_run(archivepath, st, species; rng_seed = 0)
                other = _ace_test_population(Val(D), T; first_count = 2)
                destination = AdaptiveCompositeElectrostaticPIC(
                    base,
                    other;
                    clouds,
                    background_charge = T(0.03125),
                    rtol = T(16) * eps(T),
                )
                init!(destination, other)
                for ps in other
                    foreach(a -> fill!(a, T(NaN)), ps.x)
                    fill!(ps.weight, T(NaN))
                    ps.q, ps.m = T(NaN), -one(T)
                end
                fill!(destination.phi, T(NaN))
                fill!(destination._state.phi, T(NaN))
                destination.time, destination.step, destination.last_dt = T(Inf), -1, T(Inf)
                owner = other[1]
                load_checkpoint!(destination, other, rawpath)
                @test other[1] === owner && length(other[1].weight) == 1
                @test isequal(_ace_test_snapshot(destination, other), saved)
                step!(st, species, h)
                step!(destination, other, h)
                @test isequal(
                    _ace_test_snapshot(destination, other),
                    _ace_test_snapshot(st, species),
                )
                @test destination._history === nothing && destination.step == 2
                load_archive!(destination, other, archivepath)
                @test isequal(_ace_test_snapshot(destination, other), saved)
                if D == 2
                    adapt!(
                        destination,
                        other;
                        refine_threshold = zero(T),
                        coarsen_threshold = zero(T),
                        max_level = 2,
                        buffer = 0,
                    )
                    @test maximum(first, destination.mesh.addresses) == 2
                end
                adapt!(
                    destination,
                    other;
                    refine_threshold = floatmax(T),
                    coarsen_threshold = floatmax(T) / 2,
                    max_level = 2,
                    buffer = 0,
                )
                @test isempty(destination.mesh.refinements)
                @test iszero(
                    composite_electrostatic_diagnostics(destination, other).accounting_defect,
                )
            end
            # Simultaneous internal face/edge/corner crossing has one time event.
            neutral = ParticleSet{D,T}(1; q = zero(T))
            for d = 1:D
                neutral.x[d][1], neutral.v[d][1] = T(2.75), one(T)
            end
            crossing =
                AdaptiveCompositeElectrostaticPIC(fine, [neutral]; clouds, rtol = T(16) * eps(T))
            init!(crossing, [neutral])
            step!(crossing, [neutral], T(0.5))
            @test length(crossing._state.step_report.crossings) == 1
            event = only(crossing._state.step_report.crossings)
            @test event.parameter == 1 // 2 && all(event.axes)
            for d = 1:D
                neutral.x[d][1], neutral.v[d][1] = T(2.5), one(T)
            end
            init!(crossing, [neutral])
            step!(crossing, [neutral], T(0.5))
            @test only(crossing._state.step_report.crossings).parameter == 1
            for d = 1:D
                neutral.x[d][1], neutral.v[d][1] = T(3), -one(T)
            end
            init!(crossing, [neutral])
            step!(crossing, [neutral], T(0.5))
            @test only(crossing._state.step_report.crossings).parameter == 0
            # A true staged physical-wall failure leaves a usable initial state.
            fast = _ace_test_population(Val(D), T)
            fast[1].v[1][1] = T(2000)
            wall = AdaptiveCompositeElectrostaticPIC(fine, fast; clouds, rtol = T(16) * eps(T))
            init!(wall, fast)
            wallbefore = _ace_test_snapshot(wall, fast)
            @test_throws ArgumentError step!(wall, fast, T(1 / 32))
            @test isequal(_ace_test_snapshot(wall, fast), wallbefore)
            step!(wall, fast, T(1 / 65536))
            @test wall.step == 1
            # A real failed endpoint/regrid solve: one coarse free unknown solves
            # in1 CG iteration, while the refined nonuniform source needs more.
            limitedmesh = CartesianAMRHierarchy(ntuple(_ -> 2, D), ntuple(_ -> T(4), D))
            q = ParticleSet{D,T}(1)
            for d = 1:D
                q.x[d][1] = T((0.75, 1.125, 0.625)[d])
            end
            limited = AdaptiveCompositeElectrostaticPIC(
                limitedmesh,
                [q];
                clouds,
                rtol = T(16) * eps(T),
                maxiter = 1,
            )
            init!(limited, [q])
            limitedbefore = _ace_test_snapshot(limited, [q])
            proposed =
                CartesianAMRHierarchy(limitedmesh.nbase, limitedmesh.L, ((0, ntuple(_ -> 1, D)),))
            @test_throws ArgumentError regrid!(limited, [q], proposed)
            @test isequal(_ace_test_snapshot(limited, [q]), limitedbefore)
            step!(limited, [q], T(1 / 128))
            @test limited.step == 1
        end
    end
end

# Intersect every ghost cell with every leaf instead of using the tree query.
@testset "Ghost shells against a direct leaf intersection" begin
    mesh = CartesianAMRHierarchy((4, 4), (4.0, 4.0), ((0, (1, 2)),); periodic = (true, false))
    for (patch, layers, block, spacing) in ((1, 1, (1:4, 1:4), 1 // 1), (2, 2, (1:2, 3:4), 1 // 2))
        shell = cartesian_amr_patch_ghosts(mesh, patch; layers)
        ranges = map(r -> (first(r)-layers):(last(r)+layers), block)
        inside(i, j) = i in block[1] && j in block[2]
        expected = [(i, j) for j in ranges[2] for i in ranges[1] if !inside(i, j)]
        @test [cell.index for cell in shell] == expected
        for cell in shell
            @test cell.lower == spacing .* (cell.index .- 1) && cell.upper == spacing .* cell.index
            side = cell.upper[2] <= 0 ? -1 : cell.lower[2] >= 4 ? 1 : 0
            turns = fld(cell.lower[1], 4)
            @test cell.exterior == (0, side) && cell.periodic_shift == (turns, 0)
            shares = map(mesh.lower, mesh.upper) do lower, upper
                prod(1:2) do d
                    shift = d == 1 ? 4 * turns : 0
                    top = min(upper[d], cell.upper[d] - shift)
                    max(top - max(lower[d], cell.lower[d] - shift), 0) / spacing
                end
            end
            @test Dict(cell.sources) == Dict(k => s for (k, s) in enumerate(shares) if s > 0)
            @test sum(last, cell.sources; init = 0 // 1) == (side == 0)
        end
    end
    # The refined cell wraps onto the first patch as four quarter shares.
    wrapped = only(filter(c -> c.index == (5, 2), cartesian_amr_patch_ghosts(mesh, 1)))
    @test map(last, wrapped.sources) == fill(1 // 4, 4)
    @test isempty(cartesian_amr_patch_ghosts(mesh, 1; layers = 0))
    @test_throws ArgumentError cartesian_amr_patch_ghosts(mesh, 3)
end

@testset "Corner voltages add their own field and do the marker's work" begin
    mesh = CartesianAMRHierarchy((3, 3), (6.0, 6.0), ((0, (2, 2)),))
    clouds = ntuple(_ -> YeeTriangularCloud(0.5), 2)
    function build(; options...)
        ps = ParticleSet{2,Float64}(1; q = 1.0, m = 2.0)
        foreach(fill!, ps.x, (2.75, 3.25))
        foreach(fill!, ps.v, (0.5, -0.25, 0.0))
        fill!(ps.weight, 1.25)
        model = AdaptiveCompositeElectrostaticPIC(mesh, [ps]; clouds, rtol = 16eps(), options...)
        return init!(model, [ps]), [ps]
    end
    # The bilinear voltage of four corners and its gradient.
    function voltage((v00, v10, v01, v11), (x, y))
        a, b = (x, y) ./ 6
        return v00 * (1 - a) * (1 - b) + v10 * a * (1 - b) + v01 * (1 - a) * b + v11 * a * b
    end
    slope((v00, v10, v01, v11), (x, y)) =
        ((v10 - v00) * (6 - y) + (v11 - v01) * y, (v01 - v00) * (6 - x) + (v11 - v10) * x, 0.0) ./
        36
    points = ((1.0, 0.5), (2.75, 3.25), (5.5, 4.0))
    fields(st) = [Float64.(composite_electric_field(st, p)) for p in points]
    shifts(corners) = [.-slope(corners, p) for p in points]
    close(a, b) = all(i -> maximum(abs, a[i] .- b[i]) <= 4096eps(), eachindex(a))
    observe(st, species) = composite_electrostatic_diagnostics(st, species)
    first_corners, second_corners = (0.0, 0.5, 0.25, 1.0), (0.5, 0.0, 1.0, 0.25)

    # Change one fixed profile to another.
    st, species = build(; electrode_corners = first_corners)
    before = observe(st, species)
    grounded = fields(first(build()))
    @test close(fields(st), map((e, s) -> e .+ s, grounded, shifts(first_corners)))
    set_electrode_corners!(st, species, second_corners)
    @test close(fields(st), map((e, s) -> e .+ s, grounded, shifts(second_corners)))
    after, change = observe(st, species), observe(st, species).electrode_transition
    @test (change.field_before, change.field_after) == (before.field_energy, after.field_energy)
    @test change.electrode_work + change.residual_work == after.field_energy - before.field_energy
    @test change.before_corners == first_corners && change.after_corners == second_corners
    saved = _ace_test_snapshot(st, species)
    set_electrode_corners!(st, species, second_corners)
    @test_throws ArgumentError set_electrode_corners!(st, species, (0.0, 1.0))
    @test isequal(_ace_test_snapshot(st, species), saved)

    # Activate a profile, take one step, remove it and restart.
    st, species = build()
    set_electrode_corners!(st, species, second_corners)
    @test close(fields(st), map((e, s) -> e .+ s, grounded, shifts(second_corners)))
    place() = ntuple(d -> Rational{BigInt}(only(species[1].x[d])), 2)
    exact_corners, start = map(Rational{BigInt}, second_corners), place()
    step!(st, species, 1 / 32)
    work = -5 // 4 * (voltage(exact_corners, place()) - voltage(exact_corners, start))
    result = observe(st, species)
    @test !iszero(work) && result.electrode.last_work == work
    @test iszero(result.accounting_defect)
    biased = fields(st)
    set_electrode_corners!(st, species, nothing)
    @test close(biased, map((e, s) -> e .+ s, fields(st), shifts(second_corners)))
    @test observe(st, species).electrode.cumulative_work == work
    restarted, others = build()
    mktempdir() do dir
        path = joinpath(dir, "corners.run")
        archive_run(path, st, species; rng_seed = 0)
        load_archive!(restarted, others, path)
    end
    @test isequal(_ace_test_snapshot(restarted, others), _ace_test_snapshot(st, species))
end

const _ACE_PROGRAM_CASES = (
    (
        label = "bilinear plates",
        neumann = false,
        flux = nothing,
        # These two profiles store different field energies.
        corners = ((0.0, 0.5, 0.25, 1.0), (0.5, 0.0, 1.0, -0.25)),
    ),
    (
        label = "fixed Neumann flux",
        neumann = (false, true),
        flux = ((0, 0), (1 // 8, (0, 1 // 4))),
        corners = ((0.0, 0.5, 0.0, 0.5), (0.25, -0.5, 0.25, -0.5)),
    ),
)

@testset "Programmed voltages, $(case.label)" for case in _ACE_PROGRAM_CASES
    first_corners, second_corners = case.corners
    grid(cells...) =
        CartesianAMRHierarchy((3, 3), (6.0, 6.0), map(c -> (0, c), cells); neumann = case.neumann)
    coarse, fine = grid((2, 2)), grid((1, 2), (2, 2))
    clouds = ntuple(_ -> YeeTriangularCloud(0.5), 2)
    function build(mesh = coarse, position = (2.75, 3.25); options...)
        ps = ParticleSet{2,Float64}(1; q = 1.0, m = 2.0)
        foreach(fill!, ps.x, position)
        foreach(fill!, ps.v, (0.5, -0.25, 0.0))
        fill!(ps.weight, 1.25)
        model = AdaptiveCompositeElectrostaticPIC(
            mesh,
            [ps];
            clouds,
            rtol = 64eps(),
            neumann_flux = case.flux,
            options...,
        )
        return init!(model, [ps]), [ps]
    end
    function voltage((v00, v10, v01, v11), (x, y))
        a, b = x / 6, y / 6
        return v00 * (1 - a) * (1 - b) + v10 * a * (1 - b) + v01 * (1 - a) * b + v11 * a * b
    end
    slope((v00, v10, v01, v11), (x, y)) =
        ((v10 - v00) * (6 - y) + (v11 - v01) * y, (v01 - v00) * (6 - x) + (v11 - v10) * x, 0.0) ./
        36
    points = ((1.0, 0.5), (2.75, 3.25), (5.5, 4.0))
    fields(model) = [Float64.(composite_electric_field(model, p)) for p in points]
    close(a, b) = all(i -> maximum(abs, a[i] .- b[i]) <= 4096eps(), eachindex(a, b))
    place(set) = map(x -> Rational{BigInt}(only(x)), only(set).x)
    grounded = (0.0, 0.0, 0.0, 0.0)
    # The repeated profile at step 3 is not a change.
    program =
        (steps = (0, 2, 3, 5), corners = (grounded, first_corners, first_corners, second_corners))
    active(step) = step < 2 ? grounded : step < 5 ? first_corners : second_corners

    st, species = build(; electrode_program = program)
    @test st.electrode_program.steps == (0, 2, 5)
    # The same run with its voltages set by hand between steps.
    manual, others = build()
    total = 0 // 1
    middle = nothing
    resumed = []
    for k = 1:6
        start = place(species)
        foreach(pair -> step!(pair..., 1 / 32), ((st, species), (manual, others), resumed...))
        k in (2, 5) && set_electrode_corners!(manual, others, active(k))
        if k == 3
            foreach(pair -> regrid!(pair..., fine), ((st, species), (manual, others), resumed...))
        end
        @test st.electrode_corners == active(k) && st.step == k
        # The whole step, including one that ends on a knot, uses the preceding voltages.
        before = map(Rational{BigInt}, active(k - 1))
        work = -5 // 4 * (voltage(before, place(species)) - voltage(before, start))
        total += work
        result = composite_electrostatic_diagnostics(st, species)
        @test iszero(work) == (k <= 2) && result.electrode.last_work == work
        @test result.electrode.cumulative_work == total && iszero(result.accounting_defect)
        # The voltages add their own gradient to the field of the grounded box.
        reference, _ = build(st.mesh, Float64.(place(species)))
        added = [.-slope(active(k), p) for p in points]
        @test close(fields(st), map((e, s) -> e .+ s, fields(reference), added))
        marker, twin = only(species), only(others)
        for (a, b) in zip((marker.x..., marker.v...), (twin.x..., twin.v...))
            @test only(a) ≈ only(b) atol = 1e-12
        end
        if k in (2, 5)
            change = result.boundary_transition
            @test change.step == k && change.count == (k == 2 ? 1 : 2)
            @test (change.before_corners, change.after_corners) == (active(k - 1), active(k))
            @test change.field_after == result.field_energy && iszero(change.neumann_work)
            @test change.electrode_work + change.residual_work ==
                  change.field_after - change.field_before
            @test !iszero(change.electrode_work)
        end
        k == 4 && (middle = HybridPlasmaPIC._checkpoint_state(st, species))
        if k in (1, 4)
            # Restart before and between changes. These models run beside the first one.
            mktempdir() do dir
                raw, archive = joinpath(dir, "program.chk"), joinpath(dir, "program.run")
                save_checkpoint(raw, st, species)
                archive_run(archive, st, species; rng_seed = 0)
                for (load!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
                    pair = build(; electrode_program = program)
                    load!(pair..., path)
                    push!(resumed, pair)
                end
            end
        end
        expected = _ace_test_snapshot(st, species)
        @test all(pair -> isequal(_ace_test_snapshot(pair...), expected), resumed)
    end
    @test length(resumed) == 4
    @test middle.schema_version === 22

    # A program fixes the voltages, and a restart needs the same program.
    saved = _ace_test_snapshot(st, species)
    @test_throws ArgumentError set_electrode_corners!(st, species, first_corners)
    @test_throws ArgumentError set_dielectric_permittivity!(st, species, 2)
    @test isequal(_ace_test_snapshot(st, species), saved)
    for other in (nothing, merge(program, (steps = (0, 2, 3, 6),)))
        model, set = build(; electrode_program = other)
        untouched = _ace_test_snapshot(model, set)
        @test_throws ArgumentError HybridPlasmaPIC._restore_checkpoint_state!(model, set, middle)
        @test isequal(_ace_test_snapshot(model, set), untouched)
    end
    for bad in (
        (steps = (1,), corners = (grounded,)),
        (steps = (0, 2), corners = (grounded,)),
        (steps = (0, 2, 2), corners = (grounded, first_corners, second_corners)),
        (steps = (0.0,), corners = (grounded,)),
        (steps = (0,), corners = (nothing,)),
        (steps = (0,), corners = ((0.0, 1.0),)),
        (steps = (0,), corners = ((0.0, NaN, 0.0, NaN),)),
    )
        @test_throws ArgumentError build(; electrode_program = bad)
    end
    fixed = (electrode_program = program, electrode_corners = first_corners)
    @test_throws ArgumentError build(; fixed...)
    @test_throws ArgumentError build(; electrode_program = program, permittivity = 2)
end

@testset "Prescribed outward flux drives its analytic field" begin
    mesh = CartesianAMRHierarchy((4, 4), (4.0, 4.0), ((0, (2, 2)),); neumann = true)
    clouds = ntuple(_ -> YeeTriangularCloud(0.25), 2)
    tight = (; clouds, rtol = 256eps())
    points = ((0.5, 0.25), (1.25, 1.75), (3.5, 2.25))
    fields(model) = [Float64.(composite_electric_field(model, p)) for p in points]
    close(a, b) = all(i -> maximum(abs, a[i] .- b[i]) <= 1e-12, eachindex(a, b))
    # Flux, field and field energy of phi = -x*y/4, -x/2 and -y/4.
    cases = (
        (((0, -1), (0, 1)), ((0, -1), (0, 1))) => (((x, y),) -> (y / 4, x / 4, 0.0), 16 / 3),
        ((-1 // 2, 1 // 2), (0, 0)) => (_ -> (0.5, 0.0, 0.0), 2.0),
        ((0, 0), (-0.25, 0.25)) => (_ -> (0.0, 0.25, 0.0), 0.5),
    )
    # A weightless tracer adds no charge and follows the prescribed field.
    function tracer(flux)
        ps = ParticleSet{2,Float64}(1; q = 1.0, m = 2.0)
        foreach(fill!, ps.x, (1.5, 2.0))
        foreach(fill!, ps.v, (0.25, -0.125, 0.0))
        fill!(ps.weight, 0.0)
        made = AdaptiveCompositeElectrostaticPIC(mesh, [ps]; tight..., neumann_flux = flux)
        return init!(made, [ps]), [ps]
    end
    st, species = tracer(first(cases[1]))
    x, v, h = [1.5, 2.0], [0.25, -0.125], 1 / 8
    previous, work = nothing, 0.0
    for (j, (flux, (field, energy))) in enumerate(cases)
        j == 1 || set_neumann_flux!(st, species, flux)
        result = composite_electrostatic_diagnostics(st, species)
        @test result.field_energy ≈ energy rtol = 1e-12
        @test close(fields(st), collect(map(field, points)))
        traces = result.neumann
        @test traces.total_prescribed_flux == result.inventory.prescribed_neumann_flux == 0
        @test maximum(abs, traces.represented_face_flux - traces.prescribed_face_flux) <= 1e-12
        if j > 1
            change = result.neumann_transition
            work += energy - previous
            @test change.count == j - 1 && change.step == st.step
            @test change.neumann_work ≈ energy - previous rtol = 1e-11
            @test change.cumulative.neumann_work ≈ work rtol = 1e-11
            @test iszero(change.electrode_work)
        end
        previous = energy
        for _ = 1:2
            v .+= h / 4 .* field(x)[1:2]
            x .+= h .* v
            v .+= h / 4 .* field(x)[1:2]
            step!(st, species, h)
            @test maximum(abs, only.(only(species).x) .- x) <= 1e-12
            @test maximum(abs, only.(only(species).v[1:2]) .- v) <= 1e-12
        end
        @test iszero(composite_electrostatic_diagnostics(st, species).accounting_defect)

        # A fresh model with the active profile continues the run.
        copied, twins = tracer(flux)
        wrong, strays = tracer(first(cases[mod1(j + 1, 3)]))
        untouched = _ace_test_snapshot(wrong, strays)
        mktempdir() do dir
            path = joinpath(dir, "flux.run")
            archive_run(path, st, species; rng_seed = 0)
            load_archive!(copied, twins, path)
            @test_throws ArgumentError load_archive!(wrong, strays, path)
        end
        @test isequal(_ace_test_snapshot(copied, twins), _ace_test_snapshot(st, species))
        @test isequal(_ace_test_snapshot(wrong, strays), untouched)
        @test _ace_test_snapshot(st, species).schema_version === (j == 1 ? 7 : 11)
    end
    uniform, sets = tracer(first(cases[2]))
    @test _ace_test_snapshot(uniform, sets).schema_version === 6

    # An ungrounded box keeps its total flux, and the same profile is no change.
    saved = _ace_test_snapshot(st, species)
    set_neumann_flux!(st, species, first(cases[3]))
    @test_throws ArgumentError set_neumann_flux!(st, species, ((0, 0), (0, 1)))
    @test_throws ArgumentError set_neumann_flux!(st, species, ((0, 0), ((0, 1, 2), 0)))
    @test isequal(_ace_test_snapshot(st, species), saved)
    @test_throws ArgumentError tracer(((0, 1), (0, 0)))

    # The field of a neutral pair adds to the prescribed field.
    function pair(flux)
        list = map([(1.0, (1.25, 1.5)), (-1.0, (2.75, 2.5))]) do (q, position)
            ps = ParticleSet{2,Float64}(1; q, m = 1.0)
            foreach(fill!, ps.x, position)
            foreach(a -> fill!(a, 0.0), ps.v)
            return ps
        end
        made = AdaptiveCompositeElectrostaticPIC(mesh, list; tight..., neumann_flux = flux)
        return init!(made, list)
    end
    swirl, (gradient, _) = cases[1]
    expected = map((e, p) -> e .+ gradient(p), fields(pair(nothing)), points)
    @test close(fields(pair(swirl)), expected)

    # Net outflow is balanced by the background that :neutralize adds.
    empty = ParticleSet{2,Float64}[]
    vacant(box, neumann_flux; options...) =
        AdaptiveCompositeElectrostaticPIC(box, empty; tight..., neumann_flux, options...)
    outflow = ((0, 1), (0, 0))
    @test_throws ArgumentError vacant(mesh, outflow)
    balanced = vacant(mesh, outflow; periodic_neutrality = :neutralize)
    result = composite_electrostatic_diagnostics(init!(balanced, empty), empty)
    @test result.background_density == 1 // 4
    @test result.inventory.prescribed_neumann_flux == 4

    # Flux belongs to Neumann axes and matches across a periodic seam.
    strip =
        CartesianAMRHierarchy((4, 4), (4.0, 4.0); periodic = (true, false), neumann = (false, true))
    for bad in (((1, -1), (0, 0)), ((0, 0), ((0, -1), (0, 1))), ((0, 0), (NaN, 0)))
        @test_throws ArgumentError vacant(strip, bad)
    end

    # phi = -x*y*z in three dimensions.
    cube = CartesianAMRHierarchy((2, 2, 2), (2.0, 2.0, 2.0), ((0, (1, 1, 1)),); neumann = true)
    solid = ParticleSet{3,Float64}[]
    model = AdaptiveCompositeElectrostaticPIC(
        cube,
        solid;
        clouds = ntuple(_ -> YeeTriangularCloud(0.25), 3),
        rtol = 256eps(),
        neumann_flux = ntuple(_ -> ((0, 0, 0, -4), (0, 0, 0, 4)), 3),
    )
    init!(model, solid)
    @test composite_electrostatic_diagnostics(model, solid).field_energy ≈ 64 / 3 rtol = 1e-12
    for (a, b, c) in ((0.25, 0.75, 0.5), (1.5, 0.5, 1.75))
        E = Float64.(composite_electric_field(model, (a, b, c)))
        @test maximum(abs, E .- (b * c, a * c, a * b)) <= 1e-12
    end
end
