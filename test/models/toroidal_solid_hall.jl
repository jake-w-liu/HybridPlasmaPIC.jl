# Magnetic induction with the Hall term in a solid torus.
using HybridPlasmaPIC, LinearAlgebra, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/saved_states.jl")
include("support/toroidal_solid.jl")

const report, fields = toroidal_solid_diagnostics, toroidal_solid_hall_fields
const BOXED = toroidal_solid_topology(BOX)
const CELLS = eachindex(BOXED.triangles)
interior(rng, t) = [randn(rng, length(t.free)); zeros(length(t.wall))]

@testset "The fields satisfy the laws of Ampère, Ohm and Faraday" begin
    rng, t = Xoshiro(1), BOXED
    psi, flux = interior(rng, t), randn(rng, length(CELLS))
    density, omega = 1 .+ rand(rng, length(CELLS)), randn(rng, length(psi))
    pressure = 1 .+ rand(rng, length(psi))
    eta, mu, charge = 1 / 8, 2, 1 / 2
    st = ToroidalSolidHall(
        BOX;
        poloidal_flux = psi,
        toroidal_flux = flux,
        electron_density = density,
        elementary_charge = charge,
        permeability = mu,
        resistivity = eta,
        angular_velocity = omega,
        electron_pressure = pressure,
    )
    f, energy = fields(st), report(st).magnetic_energy
    @test Float64.(f.poloidal_flux) == psi
    @test Float64.(f.toroidal_flux) == flux
    @test f.poloidal_edge_flux ≈ [2pi * (psi[a] - psi[b]) for (a, b) in f.edges]
    # Two triangles share each free edge. The wall has five more edges.
    @test length(f.edges) == (3 * length(CELLS) - 5) ÷ 2
    keys = Any[t.free; f.edges]
    function sample(name, k, lambda)
        point = f.samples[k][findfirst(==(lambda), POINTS)]
        return Float64.(collect(getproperty(point, name)))
    end
    J(at...) = sample(:J, at...)
    B(at...) = sample(:B, at...)
    E(at...) = sample(:E, at...)
    for k in CELLS
        at = map(lambda -> functions_at(t, k, lambda), POINTS)
        # The poloidal field is the curl of (psi/R) along phi. In a triangle R*B_phi is constant.
        for (p, lambda, point) in zip(at, POINTS, f.samples[k])
            @test Float64(point.volume) ≈ p.volume
            @test J(k, lambda) ≈ combined(p, :value, keys, f.current)
            @test E(k, lambda) ≈ combined(p, :value, keys, f.electric)
            @test B(k, lambda)[[1, 3]] ≈ combined(p, :curl, t.free, psi)[[1, 3]]
        end
        toroidal = map(lambda -> B(k, lambda)[2], POINTS)
        @test all(≈(toroidal[1] * at[1].R), map((b, p) -> b * p.R, toroidal, at))
        @test sum(map((b, p) -> b * p.volume / (2pi * p.R), toroidal, at)) ≈ flux[k]
        weight = sum(p -> p.volume / (2pi * p.R^2), at)
        @test Float64(f.toroidal_flux_weights[k]) ≈ weight
    end

    law(integrand) = tested(integrand, t, keys)
    curl = law((k, lambda, at, w) -> along(B(k, lambda), w.curl) / mu)
    @test gap(law((k, lambda, at, w) -> along(J(k, lambda), w.value)), curl) <= 1e-13
    # E = eta*J + (J x B - grad(p))/(e*n) - u x B with the velocity u = R*omega along phi.
    part(values, k, lambda) = sum(lambda .* values[collect(t.triangles[k])])
    moving(k, lambda, at) = part(omega, k, lambda) * at.R * times([0, 1, 0], B(k, lambda))
    function pushed(k, at)
        g = mixture(map(i -> pressure[i], t.triangles[k]), at.gradient)
        return [g[1], 0, g[2]] / (charge * density[k])
    end
    function ohm(k, lambda, at)
        hall = times(J(k, lambda), B(k, lambda)) / (charge * density[k])
        return eta * J(k, lambda) + hall - pushed(k, at) - moving(k, lambda, at)
    end
    right = law((k, lambda, at, w) -> along(ohm(k, lambda, at), w.value))
    @test gap(law((k, lambda, at, w) -> along(E(k, lambda), w.value)), right) <= 1e-13

    # The state is exact, so the change in a tiny step shows the rate.
    h = 2.0^-40
    after = fields(step!(st, h))
    rate(name) = Float64.((getproperty(after, name) .- getproperty(f, name)) ./ big(h))
    @test gap(rate(:poloidal_flux)[t.free], -f.electric[t.free]) <= 1e-9
    circulation = map(CELLS) do k
        at = functions_at(t, k, POINTS[1])
        return -combined(at, :curl, keys, f.electric)[2] * 3 * at.volume / (2pi * at.R)
    end
    @test gap(rate(:toroidal_flux), circulation) <= 1e-9
    whole(density) =
        sum(CELLS) do k
            sum(POINTS) do lambda
                at = functions_at(t, k, lambda)
                return at.volume * density(k, lambda, at)
            end
        end
    @test Float64(energy) ≈ whole((k, lambda, at) -> sum(abs2, B(k, lambda)) / 2mu)
    work, close = report(st).last_work, (; rtol = 1e-9)
    @test isapprox(work.ohmic_heat / h, whole((k, l, at) -> eta * sum(abs2, J(k, l))); close...)
    turned = whole((k, l, at) -> along(J(k, l), moving(k, l, at)))
    @test isapprox(work.rotation_work / h, turned; close...)
    expanded = whole((k, l, at) -> along(J(k, l), pushed(k, at)))
    @test isapprox(work.pressure_work / h, expanded; close...)
    @test all(!iszero, (work.ohmic_heat, work.rotation_work, work.pressure_work))
    saved = H._tsh_checkpoint_snapshot(step!(st, h / 2))
    @test H._tsh_restore!(st, saved).prior_work == work
end

@testset "A field proportional to 1/R carries no current" begin
    flux = 2 .* fields(ToroidalSolidHall(BOX)).toroidal_flux_weights
    st = step!(ToroidalSolidHall(BOX; toroidal_flux = flux, resistivity = 1 / 8), 1 / 2)
    f = fields(st)
    @test f.toroidal_flux == flux
    @test all(iszero, f.poloidal_flux)
    @test all(iszero, f.current)
end

# Relative errors of the decay rates of two modes on a mesh of n by n squares.
function decay_errors(n)
    far = 1024
    node(i, j) = i + (n + 1) * (j - 1)
    vertices = [(far + 2i / n - 1, 2j / n - 1) for j = 0:n for i = 0:n]
    triangles = NTuple{3,Int}[]
    for j = 1:n, i = 1:n
        a, b, c, d = node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)
        push!(triangles, (a, b, c), (a, c, d))
    end
    mesh = ToroidalSolidGrid(vertices, triangles; R0 = far)
    t = toroidal_solid_topology(mesh)
    psi = [cospi(x / 2) * cospi(z / 2) for (x, z) in t.meridian]
    flux = [sinpi(centroid(t, k)[2] / 2) for k in eachindex(t.triangles)]
    # A large elementary charge removes the Hall term.
    options = (; elementary_charge = 2.0^40, resistivity = 1)
    st = ToroidalSolidHall(mesh; poloidal_flux = psi, toroidal_flux = flux, options...)
    f = fields(step!(st, 1 / 256))
    remaining(new, old) = Float64(sum(new .* old) / sum(abs2, old))
    left = remaining(f.poloidal_flux, psi), remaining(f.toroidal_flux, flux)
    return abs.(-256 .* log.(left) ./ (pi^2 / 2, pi^2 / 4) .- 1)
end

@testset "Diffusion follows the lowest modes of a square column" begin
    # The section [-1, 1]^2 lies so far from the axis that the torus is straight. Its lowest
    # modes cos(pi*x/2)*cos(pi*z/2) and sin(pi*z/2) decay at the rates pi^2/2 and pi^2/4.
    coarse, fine = decay_errors(2), decay_errors(4)
    # On this mesh linear elements give the first rate the errors 0.62 and 0.16.
    @test all(fine .< 0.17)
    @test all(log2.(coarse ./ fine) .> 1.7)
end

function wave(; options...)
    weights = fields(ToroidalSolidHall(BOX)).toroidal_flux_weights
    return ToroidalSolidHall(
        BOX;
        poloidal_flux = [(1 - x^2) * (1 - z^2) for (x, z) in BOXED.meridian],
        toroidal_flux = Float64.(weights) .* (1 .+ CELLS ./ 8),
        options...,
    )
end

@testset "The time integration has the fourth order" begin
    runs = map(steps -> drift(wave, d -> d.magnetic_energy, 1 / 8, steps), (4, 8, 16))
    coarse, middle, fine = map(runs) do (st, _)
        f = fields(st)
        return Float64.([f.poloidal_flux; f.toroidal_flux])
    end
    change(a, b) = maximum(abs, a .- b)
    @test 3.5 < log2(change(coarse, middle) / change(middle, fine)) < 4.5
    # Without resistivity only the error of the time integration changes the energy.
    @test abs(runs[2][2]) < abs(runs[1][2]) / 16
    d = report(runs[2][1])
    @test (d.time, d.step) == (1 / 8, 8)
end

@testset "A restart repeats the run" begin
    none(rows) = rows[1:0]
    turning = (; angular_velocity = last.(BOXED.meridian), electron_pressure = 1)
    fresh() = wave(; resistivity = 1 / 8, turning...)
    check_restart(
        fresh,
        st -> step!(st, 1 / 32);
        refused = [
            "family or phase differs" => put(1, :schema),
            "mass-solve policy differs" => put(raise, :configuration, :resistivity),
            "invalid precision or range" => put(Inf, :last_dt),
            "nonzero clock" => put(0, :step),
            "does not tile" => put(raise, :opening_time),
            "magnetic cochains differ" => put(none, :state, :magnetic),
            "electric or current cochains differ" => put(none, :state, :current),
            "invalid energy, flux or residual" => put(-, :state, :energy),
            "invalid work receipt" => put(-, :last_work, :ohmic_heat),
            "cumulative flux or energy" => put(raise, :initial_energy),
            "opening flux or energy differs" => put(raise, :opening, 1),
            "closing cochains differ" => put(nextfloat, :state, :electric, 1),
        ],
    )
    # A file can also hold the state before the first step.
    st = wave()
    saved = H._tsh_checkpoint_snapshot(st)
    H._tsh_restore!(step!(st, 1 / 32), saved)
    @test isempty(differences(saved_state(st), saved_state(wave())))
    @test isempty(differences(saved_state(init!(step!(wave(), 0))), saved_state(st)))
end

@testset "The opening clock has room for every earlier solid Hall step" begin
    st = ToroidalSolidHall(BOX)
    step!(step!(st, nextfloat(0.0)), 1 / 32)
    saved = H._tsh_checkpoint_snapshot(st)
    @test saved.time == saved.last_dt
    @test H._tsh_restore!(st, saved) === st
    damaged = (; saved..., step = 3)
    @test_throws "does not tile" H._tsh_restore!(st, damaged)
    @test H._tsh_checkpoint_snapshot(st) == saved
end

@testset "Absent Hall loads cannot contribute earlier work" begin
    for (options, term) in (
        ((;), :ohmic_heat),
        ((; angular_velocity = 1), :pressure_work),
        ((; electron_pressure = 1), :rotation_work),
        # A constant pressure is present in the input but has zero gradient.
        ((; electron_pressure = 1), :pressure_work),
    )
        st = ToroidalSolidHall(BOX; options...)
        saved = H._tsh_checkpoint_snapshot(step!(step!(st, 1 / 32), 1 / 64))
        @test iszero(H._tsh_restore!(st, saved).total_work[term])
        # Keep both energy balances, the cumulative sum and the last step intact.
        damaged = saved
        compensate = term === :ohmic_heat ? raise : lower
        for record in (:prior_work, :total_work)
            damaged = put(raise, record, term)(damaged)
            damaged = put(compensate, record, :solve_defect)(damaged)
        end
        @test_throws "invalid work receipt" H._tsh_restore!(st, damaged)
        @test H._tsh_checkpoint_snapshot(st) == saved
        st.prior_work, st.total_work = damaged.prior_work, damaged.total_work
        @test_throws "invalid work receipt" report(st)
        @test_throws "invalid work receipt" step!(st, 1 / 32)
        @test_throws "invalid work receipt" H._tsh_checkpoint_snapshot(st)
    end
end

@testset "Refused steps and inputs" begin
    st = step!(wave(), 1 / 32)
    check_rejected(() -> step!(st, -1), "timestep must be nonnegative", st)
    check_rejected(() -> step!(st, 1e300), "outside its materialized range", st)
    st._busy[] = true
    @test_throws "already has an active operation" step!(st, 1)
    refused(message; options...) = message => () -> ToroidalSolidHall(BOX; options...)
    check_inputs(
        refused("poloidal flux must be zero at the conducting wall"; poloidal_flux = ones(7)),
        refused("poloidal flux must match"; poloidal_flux = zeros(6)),
        refused("toroidal flux must match"; toroidal_flux = zeros(6)),
        refused("density must match the triangle count"; electron_density = ones(6)),
        refused("electron density must be positive"; electron_density = 0),
        refused("elementary charge must be positive"; elementary_charge = 0),
        refused("permeability must be positive"; permeability = -1),
        refused("requires nonnegative resistivity"; resistivity = -1),
        refused("two positive residual tolerances"; rtol = 0),
        refused("two positive residual tolerances"; ohm_atol = -1),
        refused("iteration limit must be a positive integer"; maxiter = -1),
        refused("mass-row residual tolerance"; toroidal_flux = 1:7, maxiter = 1, rtol = 1e-12),
        refused("angular velocity must be a finite real"; angular_velocity = Inf),
        refused("electron pressure must be nonnegative"; electron_pressure = -1),
    )
end

@testset "The scaled mass matrix rounds its product once" begin
    rng, st, Q = Xoshiro(2), ToroidalSolidHall(BOX), Rational{BigInt}
    A = st.mass
    exact(input) = [Float64(sum(v * Q(input[j]) for (j, v) in row) / A.scale) for row in A.rows]
    n = size(A, 1)
    # The last input leaves the range of the certified sums.
    for input in (randn(rng, n), [1.0; zeros(n - 1)], 1e-300 .* randn(rng, n))
        @test mul!(zeros(n), A, input) == exact(input)
    end
end

@testset "Only a published clock can start the next solid toroidal step" begin
    st = step!(ToroidalSolidHall(BOX), 1 / 32)
    st.time = 1 / 16
    @test_throws "clock changed" toroidal_solid_diagnostics(st)
    @test_throws "clock changed" step!(st, 1 / 64)
    @test st.step == 1
    st.time = 1 / 32
    step!(st, 1 / 64)
    @test H._tsh_checkpoint_snapshot(st).time == 3 / 64
end
