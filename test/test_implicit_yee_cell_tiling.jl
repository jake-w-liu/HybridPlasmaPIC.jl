using Test
using LinearAlgebra
using HybridPlasmaPIC

const _CellTilingQ = Rational{BigInt}

function _cell_tiling_snapshot(state, species)
    saved = HybridPlasmaPIC._checkpoint_state(state, species)
    report = saved.last_report
    values =
        report === nothing ? nothing :
        NamedTuple{fieldnames(typeof(report))}(
            ntuple(i -> getfield(report, i), fieldcount(typeof(report))),
        )
    return merge(saved, (last_report = values,))
end

# Exact ∫ hat_c(y) rho_a(y-m) dy, with the unit hat of half-width h centered at c
# and the normalized triangular density of half-width a centered at m. The
# integrand is quadratic between the kinks c and m, so Simpson's rule is exact.
function _cell_tiling_overlap(c, h, m, a)
    lo, hi = max(c - h, m - a), min(c + h, m + a)
    lo < hi || return zero(_CellTilingQ)
    points = sort!(unique!([lo; filter(t -> lo < t < hi, [c, m]); hi]))
    f(y) = max(zero(y), 1 - abs(y - c) / h) * max(zero(y), (a - abs(y - m)) / a^2)
    total = zero(_CellTilingQ)
    for j = 2:length(points)
        l, r = points[j-1], points[j]
        total += (r - l) * (f(l) + 4 * f((l + r) / 2) + f(r)) / 6
    end
    return total
end

# Periodic nodal charge from the image sum over k. With a <= P, dx <= P/2 and
# x in [0,P), only |k| <= 2 can overlap a hat centered in [0,P); -4:4 is ample.
function _cell_tiling_charge(species, n, h, P, a, node_background)
    charge = fill(_CellTilingQ(node_background), n)
    for ps in species, p in eachindex(ps.weight)
        x = _CellTilingQ(ps.x[1][p])
        qw = _CellTilingQ(ps.q) * _CellTilingQ(ps.weight[p])
        for i = 0:(n-1), k = -4:4
            charge[i+1] += qw * _cell_tiling_overlap(i * h, h, x + k * P, a)
        end
    end
    return charge
end

function _cell_tiling_cayley(A, initial, h)
    identity = Matrix{_CellTilingQ}(I, length(initial), length(initial))
    half = _CellTilingQ(h) / 2
    return (identity - half * A) \ ((identity + half * A) * _CellTilingQ.(initial))
end

function _cell_tiling_pair(::Type{T}, positions, velocities) where {T}
    D = length(first(positions))
    species = [
        ParticleSet{D,T}(1; q = -one(T), m = one(T)),
        ParticleSet{D,T}(1; q = one(T), m = one(T)),
    ]
    for (s, ps) in enumerate(species)
        for d = 1:D
            ps.x[d][1] = positions[s][d]
        end
        for c = 1:3
            ps.v[c][1] = velocities[s][c]
        end
    end
    return species
end

function _cell_tiling_receipts(r, gate)
    @test r.gauss <= gate && r.continuity <= gate
    @test r.energy_change == sum(r.defects)
    @test iszero(r.defects[2]) && iszero(r.curl_adjoint_work)
    @test r.defects[1] == r.particle_residual_work
    @test r.defects[4] == r.field_residual_work + r.curl_adjoint_work
end

function _cell_tiling_roundtrip(st, species, dt)
    mktempdir() do directory
        checkpoint = joinpath(directory, "cell.chk")
        archive = joinpath(directory, "cell.run")
        save_checkpoint(checkpoint, st, species)
        saved = _cell_tiling_snapshot(st, species)
        step!(st, species, dt)
        load_checkpoint!(st, species, checkpoint)
        @test isequal(_cell_tiling_snapshot(st, species), saved)
        archive_run(archive, st, species; rng_seed = 0)
        step!(st, species, dt)
        load_archive!(st, species, archive)
        @test isequal(_cell_tiling_snapshot(st, species), saved)
    end
end

@testset "Compatible Yee cell-tiled period and wide clouds" begin
    Q = _CellTilingQ
    for T in (Float32, Float64)
        gate = Q(256eps(T))
        g = YeeGrid((3,), (one(T),); boundaries = (:periodic,))
        h = Q(g.dx[1])
        P = 3h
        @testset "inexact stored tiling $T" begin
            # T(1)/3 rounds down in Float64 and up in Float32.
            @test P == (T === Float64 ? 1 - 1 // big(2)^54 : 1 + 1 // big(2)^25)
            @test P != Q(g.L[1])
            # The admitted width and position bound is P, not the stored L = 1.
            unit = _cell_tiling_pair(T, ((one(T),), (one(T),)), (zeros(T, 3), zeros(T, 3)))
            if T === Float32
                shape1 = YeeTriangularCloud(one(T))
                admitted = ImplicitYeeEMPICStepper(g, unit; shape = shape1, c = one(T))
                @test admitted isa ImplicitYeeEMPICStepper
            else
                @test_throws ArgumentError ImplicitYeeEMPICStepper(
                    g,
                    unit;
                    shape = YeeTriangularCloud(T(1 / 4)),
                    c = one(T),
                )
                @test_throws ArgumentError ImplicitYeeEMPICStepper(
                    g,
                    ParticleSet{1,T}[];
                    shape = YeeTriangularCloud(one(T)),
                    c = one(T),
                )
            end
            @test_throws ArgumentError ImplicitYeeEMPICStepper(
                g,
                ParticleSet{1,T}[];
                shape = YeeTriangularCloud(nextfloat(one(T))),
                c = one(T),
            )
        end
        @testset "seam lift uses the cell period $T" begin
            x0 = prevfloat(one(T))
            v0 = (T(1 / 4), zero(T), zero(T))
            species = _cell_tiling_pair(T, ((x0,), (x0,)), (v0, v0))
            st = ImplicitYeeEMPICStepper(
                g,
                species;
                shape = YeeTriangularCloud(T(1 / 4)),
                c = one(T),
            )
            init!(st, species)
            step!(st, species, T(1 / 8))
            # Zero charge, current and force: x1 = x0 + 1/32 - P exactly.
            expected = T === Float64 ? 1 // 32 - 1 // big(2)^54 : 1 // 32 - 3 // big(2)^25
            @test expected == Q(x0) + 1 // 32 - P
            @test expected != Q(x0) + 1 // 32 - Q(g.L[1])
            for ps in species
                @test Q(ps.x[1][1]) == expected
                @test all(c -> isequal(ps.v[c][1], v0[c]), 1:3)
            end
            @test all(iszero, st.charge_n) && all(iszero, st.charge_np1)
            @test all(a -> all(iszero, a), st.J)
            @test iszero(st.last_report.path_error)
        end
        @testset "vacuum Cayley on an inexact period $T" begin
            n = 3
            species = ParticleSet{1,T}[]
            st = ImplicitYeeEMPICStepper(
                g,
                species;
                shape = YeeTriangularCloud(T(1 / 4)),
                c = one(T),
                nonlinear_rtol = 32eps(T),
                nonlinear_atol = 32eps(T),
                max_newton = 40,
            )
            st.fields.E[2] .= (T(1 / 8), -T(1 / 8), T(1 / 16))
            st.fields.E[3] .= (zero(T), T(1 / 16), -T(1 / 32))
            st.fields.B[2] .= (T(1 / 32), zero(T), -T(1 / 16))
            st.fields.B[3] .= (-T(1 / 64), T(1 / 32), zero(T))
            bx = copy(st.fields.B[1])
            initial = vcat(st.fields.E[2:3]..., st.fields.B[2:3]...)
            init!(st, species)
            s = 1 / h
            A = zeros(Q, 4n, 4n) # (Ey, Ez, By, Bz), c = 1, cyclic incidence / dx.
            for i = 1:n
                previous, next = mod1(i - 1, n), mod1(i + 1, n)
                # Ey'=-D- Bz, Ez'=D- By; By'=D+ Ez, Bz'=-D+ Ey.
                A[i, 3n+i], A[i, 3n+previous] = -s, s
                A[n+i, 2n+i], A[n+i, 2n+previous] = s, -s
                A[2n+i, n+next], A[2n+i, n+i] = s, -s
                A[3n+i, next], A[3n+i, i] = -s, s
            end
            @test A == -transpose(A)
            dt = T(1 / 8)
            reference = _cell_tiling_cayley(A, initial, dt)
            step!(st, species, dt)
            r = st.last_report
            endpoint = vcat(st.fields.E[2:3]..., st.fields.B[2:3]...)
            # Skew generator: inverse(I-hA/2) has norm <= 1 (12 rows).
            budget = 8 * (Q(r.tolerance) + Q(eps(T)))
            @test maximum(abs, Q.(endpoint) - reference) <= budget
            @test !all(iszero, st.fields.B[2]) && !all(iszero, st.fields.B[3])
            @test isequal(st.fields.B[1], bx)
            @test all(iszero, st.fields.E[1]) && all(a -> all(iszero, a), st.J)
            _cell_tiling_receipts(r, gate)
        end
        @testset "wide-cloud image deposit on an inexact period $T" begin
            a = T(9 / 10)
            # Images +-2 reach the window because (a + dx)/P > 1.
            @test Q(a) + h > P
            species = _cell_tiling_pair(
                T,
                ((T(99 / 100),), (T(1 / 20),)),
                ((T(1 / 2), T(1 / 16), zero(T)), (-T(1 / 2), zero(T), T(1 / 32))),
            )
            st = ImplicitYeeEMPICStepper(g, species; shape = YeeTriangularCloud(a), c = one(T))
            init!(st, species)
            @test st.charge_n == _cell_tiling_charge(species, 3, h, P, Q(a), 0)
            @test !all(iszero, st.charge_n)
            step!(st, species, T(1 / 8))
            _cell_tiling_receipts(st.last_report, gate)
            @test all(ps -> 0 <= Q(ps.x[1][1]) < P, species)
            @test st.charge_np1 == _cell_tiling_charge(species, 3, h, P, Q(a), 0)
            saved = HybridPlasmaPIC._checkpoint_state(st, species)
            @test saved.schema == 10
            @test saved.configuration.geometry === :periodic_folded_cloud_cell_tiling_v1
            _cell_tiling_roundtrip(st, species, T(1 / 8))
        end
        @testset "uniform background on an inexact period $T" begin
            electrons = ParticleSet{1,T}(3; q = -one(T), m = one(T))
            electrons.x[1] .= (zero(T), g.dx[1], 2 * g.dx[1])
            fill!(electrons.weight, g.dx[1])
            fill!(electrons.v[1], T(1 / 8))
            species = [electrons]
            a = T(1 / 2)
            # The exact uniform integral is P, not L: q*w sums to -3dx.
            st = ImplicitYeeEMPICStepper(
                g,
                species;
                shape = YeeTriangularCloud(a),
                c = one(T),
                background_charge = 1,
            )
            init!(st, species)
            @test all(iszero, st.charge_n)
            diag = implicit_yee_em_diagnostics(st, species)
            @test diag.background_charge == P && diag.mobile_charge == -P
            step!(st, species, T(1 / 8))
            _cell_tiling_receipts(st.last_report, gate)
            @test st.charge_np1 == _cell_tiling_charge(species, 3, h, P, Q(a), h)
            @test HybridPlasmaPIC._checkpoint_state(st, species).schema == 14
            _cell_tiling_roundtrip(st, species, T(1 / 8))
        end
        @testset "wide cloud keeps exact partition of unity $T" begin
            n = 4
            wide = YeeGrid((n,), (T(n),); boundaries = (:periodic,))
            a = T(n) # a = P: (a + dx)/P > 1 needs images +-2.
            for shift in (zero(T), T(3 / 8))
                electrons = ParticleSet{1,T}(n; q = -one(T), m = one(T))
                electrons.x[1] .= T.(0:(n-1)) .+ shift
                fill!(electrons.v[1], T(1 / 8))
                species = [electrons]
                st = ImplicitYeeEMPICStepper(
                    wide,
                    species;
                    shape = YeeTriangularCloud(a),
                    c = one(T),
                    background_charge = 1,
                )
                init!(st, species)
                # Electrons on a shifted node lattice and unit background cancel.
                @test all(iszero, st.charge_n)
                @test st.charge_n == _cell_tiling_charge(species, n, 1, n, Q(a), 1)
                step!(st, species, T(1 / 8))
                _cell_tiling_receipts(st.last_report, gate)
                @test st.charge_np1 == _cell_tiling_charge(species, n, 1, n, Q(a), 1)
                saved = HybridPlasmaPIC._checkpoint_state(st, species)
                @test saved.schema == 14
                @test saved.configuration.geometry === :periodic_folded_cloud_cell_tiling_v1
            end
            @test_throws ArgumentError ImplicitYeeEMPICStepper(
                wide,
                ParticleSet{1,T}[];
                shape = YeeTriangularCloud(nextfloat(T(n))),
                c = one(T),
            )
        end
        @testset "planar inexact period persistence $T" begin
            planar = YeeGrid((3, 3), (one(T), one(T)); boundaries = (:periodic, :periodic))
            species = _cell_tiling_pair(
                T,
                ((T(9 / 10), T(1 / 5)), (T(3 / 10), T(19 / 20))),
                ((T(1 / 8), -T(1 / 16), T(1 / 32)), (-T(1 / 16), T(1 / 8), zero(T))),
            )
            st = ImplicitYeeEMPICStepper(
                planar,
                species;
                shape = YeeTriangularCloud(T(1 / 2)),
                c = one(T),
            )
            init!(st, species)
            step!(st, species, T(1 / 8))
            _cell_tiling_receipts(st.last_report, gate)
            saved = HybridPlasmaPIC._checkpoint_state(st, species)
            @test saved.schema == 12
            @test saved.configuration.geometry === :periodic_planar_tensor_cell_tiling_v1
            _cell_tiling_roundtrip(st, species, T(1 / 8))
        end
        @testset "exact tiling keeps schema 2 $T" begin
            n = 16
            exact = YeeGrid((n,), (T(n),); boundaries = (:periodic,))
            electrons = ParticleSet{1,T}(n; q = -one(T), m = one(T))
            ions = ParticleSet{1,T}(n; q = one(T), m = T(100))
            electrons.x[1] .= T.(0:(n-1)) .+ T(1 / 4)
            ions.x[1] .= T.(0:(n-1))
            species = [electrons, ions]
            st = ImplicitYeeEMPICStepper(
                exact,
                species;
                shape = YeeTriangularCloud(one(T)),
                c = T(10),
            )
            init!(st, species)
            saved = HybridPlasmaPIC._checkpoint_state(st, species)
            @test saved.schema == 2
            @test saved.configuration.geometry === :periodic_three_image_exact_tiling_v1
            # Widths above L/2 up to one period are admitted on exact tilings.
            shape9 = YeeTriangularCloud(T(9))
            admitted = ImplicitYeeEMPICStepper(exact, species; shape = shape9, c = T(10))
            @test admitted isa ImplicitYeeEMPICStepper
            @test_throws ArgumentError ImplicitYeeEMPICStepper(
                exact,
                species;
                shape = YeeTriangularCloud(nextfloat(T(n))),
                c = T(10),
            )
        end
    end
end
