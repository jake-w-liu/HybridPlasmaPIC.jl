# Unequal PEC cells checked against direct integrals of the cloud over the mesh.
# Every integrand is a piecewise polynomial of degree at most three, for which
# Simpson's rule between breakpoints is exact.
module NonuniformImplicitYeeTests
using HybridPlasmaPIC, LinearAlgebra, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const NODES = [0.0, 0.5, 1.5, 2.25, 4.0]
const X = Q.(NODES)
const WIDTH = diff(X)
const DUAL = [WIDTH[1]; WIDTH[1:3] .+ WIDTH[2:4]; WIDTH[4]] ./ 2
const HALF = Q(0.625)
const C = 3.0

function simpson(f, low, high, breaks)
    high > low || return zero(Q)
    points = sort!(unique!([low; filter(b -> low < b < high, collect(Q, breaks)); high]))
    return sum(1:(length(points)-1)) do i
        a, b = points[i], points[i+1]
        (b - a) * (f(a) + 4 * f((a + b) / 2) + f(b)) / 6
    end
end

cloud(s) = (HALF - abs(s)) / HALF^2
# Linear nodal basis, continued as a constant beyond each plate.
function hat(i, s)
    i > 1 && s < X[i] && return max(zero(Q), (s - X[i-1]) / WIDTH[i-1])
    i < length(X) && s > X[i] && return max(zero(Q), (X[i+1] - s) / WIDTH[i])
    return one(Q)
end
cell_share(i, x) = simpson(s -> cloud(s - x), max(X[i], x - HALF), min(X[i+1], x + HALF), (x,))
node_share(i, x) = simpson(s -> cloud(s - x) * hat(i, s), x - HALF, x + HALF, [x; X])
function path_mean(f, x, y)
    x == y && return f(x)
    breaks = [X; X .- HALF; X .+ HALF]
    return simpson(f, min(x, y), max(x, y), breaks) / abs(y - x)
end

function plasma(counts = (4, 3))
    electrons = ParticleSet{1,Float64}(counts[1]; q = -1.0, m = 1.0)
    ions = ParticleSet{1,Float64}(counts[2]; q = 1.0, m = 2.0)
    electrons.x[1] .= [0.3, 1.45, 2.0, 3.7][1:counts[1]]
    ions.x[1] .= [0.9, 2.4, 3.1, 1.2, 2.8][1:counts[2]]
    for (ps, shift) in ((electrons, 0.0), (ions, 0.2)), p in eachindex(ps.weight)
        ps.weight[p] = 0.25 + p / 32
        ps.v[1][p] = p == 1 ? -0.3 : 0.5 - shift
        ps.v[2][p], ps.v[3][p] = 0.2p - shift, 0.4 - 0.1p
    end
    return [electrons, ions]
end

function cavity(species; nodes = NODES, kwargs...)
    st = ImplicitYeeEMPICStepper(
        NonuniformYeeGrid(nodes),
        species;
        shape = YeeTriangularCloud(Float64(HALF)),
        c = C,
        background_charge = 0.125,
        nonlinear_rtol = 1e-11,
        kwargs...,
    )
    st.fields.E[1] .= 0.1
    st.fields.E[2][2:4] .= [0.2, -0.1, 0.15]
    st.fields.E[3][2:4] .= [-0.05, 0.1, 0.2]
    st.fields.B[2] .= [0.02, -0.04, 0.03, 0.01]
    st.fields.B[3] .= [0.05, 0.01, -0.03, 0.04]
    return init!(st, species)
end

snapshot(st, species) = deepcopy((
    E = map(a -> Q.(a), st.fields.E),
    B = map(a -> Q.(a), st.fields.B),
    x = [Q.(ps.x[1]) for ps in species],
    v = [map(a -> Q.(a), ps.v) for ps in species],
))
state(st, species) = (st.fields.E, st.fields.B, st.J, st.time[], [(ps.x, ps.v) for ps in species])

gamma(u) = Q(sqrt(1 + BigFloat(sum(abs2, u)) / C^2))
function energy(s, species, relativistic)
    kinetic = sum(zip(species, s.v)) do (ps, v)
        sum(eachindex(ps.weight)) do p
            u = ntuple(c -> v[c][p], 3)
            factor = relativistic ? Q(C)^2 * (gamma(u) - 1) : sum(abs2, u) / 2
            Q(ps.weight[p]) * Q(ps.m) * factor
        end
    end
    square(a, weights) = sum(weights .* a .^ 2)
    electric = square(s.E[1], WIDTH) + square(s.E[2], DUAL) + square(s.E[3], DUAL)
    magnetic = square(s.B[2], WIDTH) + square(s.B[3], WIDTH)
    return kinetic + (electric + Q(C)^2 * magnetic) / 2
end

function charge(s, species)
    return map(eachindex(X)) do i
        mobile = sum(zip(species, s.x)) do (ps, x)
            sum(p -> Q(ps.q) * Q(ps.weight[p]) * node_share(i, x[p]), eachindex(x))
        end
        mobile + DUAL[i] / 8
    end
end

function check_step(st, species, before, after, dt, relativistic)
    tau, close = Q(dt), <=(1e-10)
    middle(old, new) = map((a, b) -> (a .+ b) ./ 2, old, new)
    E, B = middle(before.E, after.E), middle(before.B, after.B)
    current = (zeros(Q, 4), zeros(Q, 5), zeros(Q, 5))
    for (s, ps) in enumerate(species), p in eachindex(ps.weight)
        x, y = before.x[s][p], after.x[s][p]
        u0, u1 = ntuple(c -> before.v[s][c][p], 3), ntuple(c -> after.v[s][c][p], 3)
        divisor = relativistic ? gamma(u0) + gamma(u1) : Q(2)
        V = (u0 .+ u1) ./ divisor
        @test close(abs(y - x - tau * V[1]))
        cells = [path_mean(z -> cell_share(i, z), x, y) for i = 1:4]
        nodes = [path_mean(z -> node_share(i, z), x, y) for i = 1:5]
        Ep = (sum(cells .* E[1]), sum(nodes .* E[2]), sum(nodes .* E[3]))
        By, Bz = sum(cells .* B[2]), sum(cells .* B[3])
        force = Ep .+ (V[2] * Bz - V[3] * By, -V[1] * Bz, V[1] * By)
        @test all(close, abs.(u1 .- u0 .- tau * Q(ps.q) / Q(ps.m) .* force))
        weight = Q(ps.q) * Q(ps.weight[p])
        current[1] .+= weight * V[1] .* cells ./ WIDTH
        for c = 2:3
            current[c][2:4] .+= weight * V[c] .* nodes[2:4] ./ DUAL[2:4]
        end
    end
    for c = 1:3
        @test all(close, abs.(Q.(st.J[c]) .- current[c]))
        relativistic || @test st.J[c] == H._from_exact.(Float64, current[c])
    end
    change(name, c) = getproperty(after, name)[c] .- getproperty(before, name)[c]
    light = tau * Q(C)^2
    @test all(close, abs.(change(:E, 1) .+ tau .* current[1]))
    inner = 2:4
    for (c, curl) in ((2, -diff(B[3])), (3, diff(B[2])))
        expected = light .* curl ./ DUAL[inner] .- tau .* current[c][inner]
        @test all(close, abs.(change(:E, c)[inner] .- expected))
        @test iszero(after.E[c][1]) && iszero(after.E[c][5])
    end
    @test all(close, abs.(change(:B, 2) .- tau .* diff(E[3]) ./ WIDTH))
    @test all(close, abs.(change(:B, 3) .+ tau .* diff(E[2]) ./ WIDTH))
    rho = charge(after, species)
    @test st.charge_np1 == rho && st.charge_n == charge(before, species)
    @test all(close, abs.(diff(after.E[1]) .- rho[inner]))
    @test close(abs(energy(after, species, relativistic) - energy(before, species, relativistic)))
    return nothing
end

@testset "Unequal PEC cells" begin
    g = NonuniformYeeGrid(NODES)
    @test only(yee_coordinates(g, :electric, 2)) == NODES
    @test only(yee_coordinates(g, :electric, 1)) == [0.25, 1.0, 1.875, 3.125]
    for nodes in ([0.0, 1.0], [0.1, 1.0, 2.0], [0.0, 1.0, 1.0], [0.0, NaN, 2.0])
        @test_throws ArgumentError NonuniformYeeGrid(nodes)
    end
    for options in ((; particle_boundary = :specular), (; subcycles = 2))
        @test_throws ArgumentError cavity(plasma(); orbit_tiles = 2, options...)
    end
    @test_throws ArgumentError cavity(plasma(); orbit_tiles = 0)

    for kinematics in (:nonrelativistic, :relativistic)
        relativistic = kinematics === :relativistic
        species, tiled_species = plasma(), plasma()
        st = cavity(species; kinematics)
        tiled = cavity(tiled_species; kinematics, orbit_tiles = 3)
        mktempdir() do directory
            file = joinpath(directory, "cavity.chk")
            for step = 1:2
                before = snapshot(st, species)
                step!(st, species, 0.25)
                step!(tiled, tiled_species, 0.25)
                check_step(st, species, before, snapshot(st, species), 0.25, relativistic)
                @test isequal(state(st, species), state(tiled, tiled_species))
                step == 1 && save_checkpoint(file, st, species)
            end
            archive = joinpath(directory, "cavity.run")
            archive_run(archive, st, species; rng_seed = 0)
            # The destinations start with two electrons and five ions.
            sizes = (2, 5)
            restored_species, archived_species = plasma(sizes), plasma(sizes)
            restored = cavity(restored_species; kinematics)
            load_checkpoint!(restored, restored_species, file)
            @test nparticles.(restored_species) == [4, 3]
            step!(restored, restored_species, 0.25)
            @test isequal(state(restored, restored_species), state(st, species))
            archived = cavity(archived_species; kinematics)
            load_archive!(archived, archived_species, archive)
            @test isequal(state(archived, archived_species), state(st, species))
            # A shorter step keeps the fastest electron inside the last cell.
            step!(archived, archived_species, 0.0625)
            step!(st, species, 0.0625)
            @test isequal(state(archived, archived_species), state(st, species))
            # The checkpoint binds the represented nodes.
            moved_species = plasma()
            moved = cavity(moved_species; kinematics, nodes = [0.0, 0.5, 1.5, 2.5, 4.0])
            @test_throws ArgumentError load_checkpoint!(moved, moved_species, file)
        end
    end

    # A trial crossing a plate leaves the completed state in place.
    species = plasma()
    species[1].v[1][1] = -2.0
    st = cavity(species)
    settled = deepcopy(state(st, species))
    @test_throws ImplicitEMConvergenceError step!(st, species, 0.25)
    @test isequal(state(st, species), settled)
end

@testset "Vacuum mode on unequal cells, $polarization" for polarization in (:Ey, :Ez)
    # The curl pair gives D'WD v = ω² M v with cell widths W and dual widths M. The
    # midpoint rule turns the phase of its lowest mode by 2 atan(c ω dt/2) per step.
    electric, magnetic, parity = polarization === :Ey ? (2, 3, -1) : (3, 2, 1)
    length_scale, dt, steps = 4.0, 0.125, 3
    errors = map((8, 16, 32)) do n
        uniform = range(0, 1; length = n + 1)
        nodes = length_scale .* (uniform .+ 0.3 .* sinpi.(2 .* uniform) ./ 2π)
        nodes[end] = length_scale
        width = diff(nodes)
        @test maximum(width) > 1.7 * minimum(width)
        dual = (width[1:(end-1)] + width[2:end]) / 2
        derivative = diff(Matrix{Float64}(I, n + 1, n + 1); dims = 1)[:, 2:n] ./ width
        squares, modes =
            eigen(Symmetric(derivative' * (width .* derivative)), Symmetric(diagm(dual)))
        frequency, mode = sqrt(squares[1]), modes[:, 1] / norm(modes[:, 1], Inf)

        vacuum = [ParticleSet{1,Float64}(0; q = 1.0, m = 1.0)]
        st = ImplicitYeeEMPICStepper(
            NonuniformYeeGrid(nodes),
            vacuum;
            shape = YeeTriangularCloud(0.25),
            c = C,
            nonlinear_rtol = 1e-11,
        )
        st.fields.E[electric][2:n] .= mode
        init!(st, vacuum)
        foreach(_ -> step!(st, vacuum, dt), 1:steps)
        phase = 2 * steps * atan(C * frequency * dt / 2)
        @test st.fields.E[electric][2:n] ≈ cos(phase) .* mode atol = 1e-9
        amplitude = parity * sin(phase) / (C * frequency)
        @test st.fields.B[magnetic] ≈ amplitude .* (derivative * mode) atol = 1e-9
        @test all(iszero, st.fields.E[5-electric]) && all(iszero, st.fields.E[1])
        return abs(frequency * length_scale / π - 1)
    end
    # Smoothly graded cells keep second order toward the cavity mode π/L.
    @test all(i -> 3.7 <= errors[i] / errors[i+1] <= 4.1, 1:2)
end
end
