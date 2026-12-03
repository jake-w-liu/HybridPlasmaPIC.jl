using HybridPlasmaPIC: TPSOpenModes as M
using LinearAlgebra
using Random
using Test

@testset "tps_return_only_joint_ports" begin
    rng = MersenneTwister(87491)
    u = Matrix(qr(randn(rng, ComplexF64, 2, 2)).Q)
    physical = randn(rng, ComplexF64, 7, 7)
    physical ./= 2opnorm(physical)
    state = randn(rng, ComplexF64, 7)
    direct = M.XReturn(u, -0.9, 0)
    delayed = M.XReturn(u, -0.9, 1.78)
    ucopy = copy(u)
    u[:, :] .= 0 # the experiment must not alias its basis input
    for λ in (0.87im, 0.024 + 0.89im)
        bare = M.reflection(M.XReturn(ucopy, 0, 0), physical, λ)
        @test bare ≈ physical
        r0 = M.reflection(direct, physical, λ)
        r1 = M.reflection(delayed, physical, λ)
        @test r1[3:end, :] ≈ r0[3:end, :]
        @test ucopy[:, 1]' * r1[1:2, :] ≈ ucopy[:, 1]' * r0[1:2, :]
        @test ucopy[:, 2]' * r1[1:2, :] ≈ exp(-1.78λ) * ucopy[:, 2]' * r0[1:2, :]
        if iszero(real(λ))
            @test r0' * r0 ≈ r1' * r1
            @test norm(r0 - r1) > 0.5 # same loss, not the same boundary condition
        end
        budget = M.network_power(delayed, physical, λ, state)
        @test budget.source_in ≈ r1 * state
        @test budget.medium_out[3:end] ≈ state[3:end]
        @test budget.medium_in[3:end] ≈ budget.source_in[3:end]
        @test budget.stored > 0
        @test abs(budget.defect) < 1e-13 * norm(state)^2
    end
    @test_throws ArgumentError M.XReturn(u, 0, 0)
    @test_throws ArgumentError M.XReturn(ucopy, NaN, 1)
    @test_throws ArgumentError M.XReturn(ucopy, 0, -1)
    @test_throws ArgumentError M.reflection(direct, physical, NaN)
    @test_throws DimensionMismatch M.network_power(direct, physical, 0.02im, [1, 2])
    ports = 1.0:7.0
    @test M.network_power(delayed, physical, 0.02im, ports) ==
          M.network_power(delayed, physical, 0.02im, ComplexF64.(ports))

    # With a matched medium and no mirror, all incident power is transmitted,
    # even when its square cannot be represented in the input sample type.
    matched = M.XReturn(ucopy, 0, 0)
    for x in (Float16[0, 0, 256], Int32[0, 0, 65536])
        budget = M.network_power(matched, Diagonal(zeros(3)), 0.0, x)
        @test budget.source_flux == budget.medium_flux == abs2(Float64(last(x)))
        @test iszero(budget.defect)
    end

    # The third (particle) port bypasses the mirror. A sub-Float64 increment
    # in either the structured medium or the outgoing view must survive there.
    net = M.XReturn(Matrix{Float64}(I, 2, 2), -0.9, 0)
    wide = 1 + big(2.0)^-80
    for (r, x) in ((wide, 1.0), (0.5, wide))
        medium = UpperTriangular([0 0 0; 0 0.25 0.125; 0 0 r])
        outgoing = view([0, 1, 0, 2, 0, x], 2:2:6)
        budget = M.network_power(net, medium, 0.0, outgoing)
        @test eltype(budget.medium_out) == Complex{BigFloat}
        @test budget.medium_out[3] == x && budget.medium_in[3] == r * x
    end
end

@testset "tps_current_parity" begin
    p, q = (M.current_projection(4, 2, parity) for parity in (-1, 1))
    @test p' * p ≈ I
    @test q' * q ≈ I
    @test norm(p' * q) < 1e-15
    @test p * p' + q * q' ≈ I
    @test M.current_projection(3, 2, 0) == I
    current = reshape(p * collect(1:18), 3, 4, 3)
    for c = 1:3, k = 1:2, ell = 0:2
        @test current[ell+1, 5-k, c] == (c == 1 ? 1 : -1) * (-1)^ell * current[ell+1, k, c]
    end
    @test_throws ArgumentError M.current_projection(3, 2, -1)
end

@testset "tps_joint_trace_elimination" begin
    rng = MersenneTwister(2913)
    for nh in (2, 4)
        nk, ng, nj = 6, 10, 6
        nf, half = nh ÷ 2, nk ÷ 2
        G, H = randn(rng, ComplexF64, ng, nj), randn(rng, ComplexF64, ng, nh)
        T, D = randn(rng, ComplexF64, nk, nk) / 8, randn(rng, ComplexF64, nk, ng) / 4
        p = M.current_projection(2, 0, -1)
        z = 0.03 + 0.91im
        faces = ntuple(2) do i
            ident = Matrix{ComplexF64}(I, nh, nh)
            sel = ((i-1)*nf+1):(i*nf)
            (;
                g = randn(rng, ComplexF64, nh, nj),
                h = ident,
                ci = ident[sel, :],
                co = ident[[nh + 1 - k for k in sel], :],
                medium = randn(rng, ComplexF64, nf + half, nf + half) / 10,
            )
        end
        nets =
            nh == 2 ? (nothing, nothing) :
            ntuple(_ -> M.XReturn(Matrix(qr(randn(rng, ComplexF64, 2, 2)).Q), -0.9, 1.78), 2)
        b = M.eliminate(z, G, H, T, D, faces, p, nets)
        @test b.field ≈ G * p + H * b.homogeneous
        @test b.outgoing ≈ T * b.incoming + D * b.field
        @test b.relative < 1e-13
        for side = 1:2
            f = faces[side]
            @test b.faces[side] ≈ f.g * p + f.h * b.homogeneous
            k = ((side-1)*half+1):side*half
            r = isnothing(nets[side]) ? f.medium : M.reflection(nets[side], f.medium, z)
            # The returning distribution must be the *joint* scattering result.
            @test [f.ci * b.faces[side]; b.incoming[k, :]] ≈
                  r * [f.co * b.faces[side]; b.outgoing[k, :]]
        end
        @test_throws DimensionMismatch M.eliminate(z, G, H, T[:, 1:5], D, faces, p, nets)
        @test_throws ArgumentError M.eliminate(0.1im, G, H, T, D, faces, p, nets)
    end
    # Contact current is algebraic. It cancels, not a second kinetic population.
    @test M.closure([2.0], [3.0], [5.0], [2.0], fill(5.0, 1, 1), fill(3.0, 1, 1)) == [0.0]
    @test_throws ErrorException M.closure([NaN], [1.0], [1.0], [1.0], ones(1, 1), ones(1, 1))
end

@testset "tps_live_complex_pole" begin
    root = 0.03 + 0.87im
    # Nonconstant null direction and complex nonlinear eigenvalue.
    op(z) = [cos(z) -sin(z); sin(z) cos(z)] * Diagonal([exp(z - root) - 1, 1 + z]) * [1 z; 0 1]
    start = 0.025 + 0.85im
    visits = ComplexF64[]
    probe(z, v) = (push!(visits, z); op(z) * v)
    s = M.solve_pole(probe, start, op(start); tolerance = 1e-12)
    @test abs(s.lambda - root) < 1e-12
    @test norm(op(s.lambda) * s.current) < 1e-12
    @test norm(s.current) ≈ 1
    @test first(visits) == start && any(==(s.lambda), visits)
    @test length(unique(visits)) > 3
    @test_throws ArgumentError M.solve_pole(probe, start, op(start); current = [0, 0])
    @test_throws ErrorException M.solve_pole(probe, start, op(start); maxiter = 0)
    @test_throws ErrorException M.solve_pole((z, v) -> [NaN, NaN], start, op(start))
end

@testset "tps_causal_green_and_energy" begin
    rng = MersenneTwister(6117)
    n, deg, L, λ = 4, 3, 9.0, 0.038 + 0.817im
    m = n * (deg + 1)
    current = randn(rng, ComplexF64, 3m)
    for es in (false, true)
        g = M.green_maps(λ, n, deg, L; es, order = 18)
        refined = M.green_maps(λ, n, deg, L; es, order = 26)
        @test norm(g.G - refined.G) / norm(g.G) < 2e-12
        @test g.H ≈ refined.H
        @test g.faces[1].g ≈ refined.faces[1].g
        @test g.faces[2].h * g.faces[1].h ≈ I
        @test norm(g.contact[:, 3m+1:5m]) == 0
        if es
            @test iszero(g.G[2m+1:end, :])
        else
            h = randn(rng, ComplexF64, 4)
            traces = map(b -> b.g * current + b.h * h, g.faces)
            b = M.electromagnetic_budget(λ, current, traces, n, deg, L)
            @test b.energy > 0
            @test b.coefficients ≈ g.G * current + g.H * h
            @test b.mismatch < 3e-12 * norm(current)
            @test abs(b.balance) < 2e-12 * b.energy
        end
    end
    @test_throws ArgumentError M.green_maps(-1, n, deg, L)
    @test_throws DimensionMismatch M.electromagnetic_budget(λ, [1], ([1], [2]), n, deg, L)
end

module TPSContourSourceTest
using Test
const DRIVER = joinpath(@__DIR__, "..", "benchmark", "tps_papers", "p2modes")
include(joinpath(DRIVER, "adaptive_lane.jl"))

@testset "physical contour refuses unbound code before execution" begin
    mktempdir() do root
        @test_throws "physical model inventory" load_contour_model(root)
        src = mkdir(joinpath(root, "model-source"))
        @test_throws "physical model inventory" load_contour_model(root)
        sentinel = joinpath(root, "must-not-run")
        pins = TOML.parsefile(joinpath(DRIVER, "adaptive-source.toml"))["source_sha256"]
        for file in keys(pins)
            write(joinpath(src, file), "touch($(repr(sentinel)))\n")
        end
        @test_throws "different physical implementation" load_contour_model(root)
        @test !ispath(sentinel)
        write(joinpath(src, "unlisted.jl"), "")
        @test_throws "physical model inventory" load_contour_model(root)
        @test !ispath(joinpath(root, "lane_1"))
    end
end
end

module TPSArchivedContourTest
using Test
include(joinpath(@__DIR__, "..", "benchmark", "tps_papers", "p2modes", "conditional_checks.jl"))

@testset "zero ratio winding is not evidence of all accepted archive samples" begin
    mktempdir() do dir
        corners = (0.024 + 0.80im, 0.075 + 0.80im, 0.075 + 1.05im, 0.024 + 1.05im)
        for n in (76, 77)
            a = ones(ComplexF64, 7, n)
            # One CCW lap with finite constant quotient phasors and maximum arc zero.
            counts = (10, 20, 10, n - 40)
            a[1, :] = [
                corners[i] + (corners[mod1(i + 1, 4)] - corners[i]) * (j / counts[i]) for
                i = 1:4 for j = 0:counts[i]-1
            ]
            @test winding(a).counts == zeros(Int, 6)
            open(io -> put_matrix(io, a), joinpath(dir, "ratio_phases.bin"), "w")
            @test_throws ErrorException archived_winding(dir, "ratio")
        end
    end
end
end

module TPSContourCoordinatorTest
using Test
using ..TPSContourSourceTest: adaptive_bytes
include(joinpath(@__DIR__, "..", "benchmark", "tps_papers", "p2modes", "adaptive_coordinator.jl"))

@testset "coordinator counts only witnessed, physically valid measurements" begin
    row = Dict(
        m => Dict(s => Dict("phase" => 0.0, "logabs" => -900.0) for s in ("boundary", "-1", "1")) for m in ("em", "es", "mirror", "delayed")
    )
    for d in values(row), s in ("-1", "1")
        merge!(d[s], Dict("action_error" => 0.0, "parity_leak" => 0.0))
    end
    mktempdir() do dir
        base = mkdir(joinpath(dir, "base"))
        function save(i)
            z = coord_z((i - 1) * AQ)
            raw = sprint(
                io ->
                    TOML.print(io, Dict("lambda" => [real(z), imag(z)], "determinants" => row)),
            )
            write(joinpath(base, "node_$i.toml"), raw)
            return "$i\t$(bytes2hex(sha256(raw)))\n"
        end
        ledger = save.(1:60)
        file = joinpath(base, "node-sha256.tsv")
        write(file, join(ledger))
        rep = census_level(fill(row, 60), 0, nothing)
        open(io -> TOML.print(io, rep), joinpath(base, "level_0.toml"), "w")
        @test length(coord_base(base)) == 60
        t = AQ ÷ 3
        bytes = adaptive_bytes(t, coord_z(t), row)
        sample = joinpath(dir, "point.bin")
        write(sample, bytes)
        receipt = "$t\t$(bytes2hex(sha256(bytes)))"
        @test coord_binary(sample, t, receipt) == coord_cols(row)
        @test_throws "unwitnessed adaptive binary" coord_binary(sample, t, "")
        row["es"]["-1"]["action_error"] = NaN
        ledger[1] = save(1)
        @test_throws "unwitnessed adaptive base" coord_base(base)
        write(file, join(ledger))
        @test_throws "invalid native determinant" coord_base(base)
    end
end
end
