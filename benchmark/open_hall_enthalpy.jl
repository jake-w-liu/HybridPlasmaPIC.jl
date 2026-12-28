# julia --startup-file=no --threads=1 --project=. benchmark/open_hall_enthalpy.jl
module OpenHallEnthalpy
using HybridPlasmaPIC, LinearAlgebra, Random

const PHYSICS = HybridModel(PolytropicElectrons(0.25, 1.0, 5 / 3))
const POLICIES = (:pressure_gradient, :enthalpy_gradient)
const DT = 0.01
const STEPS = 10
rms(a) = sqrt(sum(abs2, a) / length(a))
norm3(v) = sqrt(sum(a -> rms(a)^2, v))

# Invert h=(5/8)(n^(2/3)-1) for a cubic along x and a single y wave.
# The two x difference errors are known exactly and the y wave is resolved.
function manufactured(cells)
    op = MixedShockOperators((cells + 1, cells), (1.0, 2π))
    x, y = op.coordinates
    n = [(1 + (a^3 + (1 + a) * sin(b)) / 5)^(3 / 2) for a in x, b in y]
    ex = [-(3a^2 + sin(b)) / 8 for a in x, b in y]
    ey = [-(1 + a) * cos(b) / 8 for a in x, b in y]
    B, ui, raw, projected = ntuple(_ -> ntuple(_ -> zeros(op.n), 3), 4)
    projection = MixedHallProjectionWorkspace(op)
    for pressure_force in POLICIES
        work = MixedHallWorkspace(op; pressure_force)
        result = mixed_hall_rhs!(raw, B, n, ui, PHYSICS, op, work)
        project_mixed_rate!(projected, raw, B, op, projection)
        err = abs.(result.E[1] - ex)
        face = maximum(err[[1, end], :])
        interior = maximum(err[2:end-1, :])
        y_error = maximum(abs, result.E[2] - ey)
        println((;
            cells,
            pressure_force,
            interior,
            face,
            y_error,
            raw = norm3(raw),
            projected = norm3(projected),
        ))
        if pressure_force === :enthalpy_gradient
            dx = op.dx[1]
            @assert abs(interior - dx^2 / 8) < 256eps() / dx
            @assert abs(face - (3dx - dx^2) / 8) < 256eps() / dx
            @assert y_error < 256eps() / dx
            @assert max(norm3(raw), norm3(projected)) < 256eps() / dx^2
        end
    end
end

# Short independent inlet test. Keep the loading, field angle and boundary
# laws of cases 42 and 46 on a smaller box, with new seeds. This measures
# early evolution only. No front is fitted and no published gate is scored.
function build(cell, protons, seed, pressure_force)
    lengths = (8.0, 4.0)
    cells = Int.(lengths ./ cell)
    op = MixedShockOperators((cells[1] + 1, cells[2]), lengths)
    rng = Xoshiro(seed)
    closed = OpenHallReservoir(1.0, -1.0, 0.0)
    load = ((0.99, protons), (0.01, protons ÷ 4))
    species = map(1:2) do s
        density, markers = load[s]
        ps = ParticleSet{2,Float64}(markers * prod(cells); q = s, m = s^2)
        for p in eachindex(ps.weight)
            ps.x[1][p], ps.x[2][p] = rand(rng) * lengths[1], rand(rng) * lengths[2]
            ps.v[1][p] = -3.3 + 0.5 * randn(rng)
            ps.v[2][p], ps.v[3][p] = 0.5 * randn(rng), 0.5 * randn(rng)
        end
        ps.weight .= density * cell^2 / markers
        assign_global_particle_ids!(ps; species = s - 1)
    end
    sources = map(collect(load)) do (density, markers)
        weight = density * cell^2 / markers
        inlet = OpenHallReservoir(density, 3.3, 0.5; tangent_spread = (0.5, 0.5), weight)
        (closed, inlet)
    end
    target = (sind(65.0), 0.0)
    st = OpenHallHybrid(
        op,
        PHYSICS,
        species,
        sources;
        pressure_force,
        rng = Xoshiro(seed + 1000),
        targets = (target, target),
        normal_field = cosd(65.0),
        ion_boundary = (:specular, :absorbing),
        field_rtol = 1e-6,
        max_levels = 12,
        max_births = 1000,
        max_particles = 50000,
        max_draws = 100000,
    )
    return init!(st, species), species
end

function paired(cell, protons, seed)
    runs = map(policy -> build(cell, protons, seed, policy), POLICIES)
    @assert runs[1][1].fields.n == runs[2][1].fields.n
    for (policy, (st, species)) in zip(POLICIES, runs)
        f = st.fields
        rate, rest = map(similar, f.B), map(zero, f.ui)
        # Uniform B at its target with ui = 0 isolates the pressure source.
        HybridPlasmaPIC._open_hall_rate!(
            st,
            rate,
            f.B,
            f.n,
            rest,
            nothing,
            nothing,
            nothing,
            nothing,
        )
        source = norm3(rate)
        policy === :enthalpy_gradient && @assert source < 1e-12
        step!(st, species, DT)
        cost = @timed for _ = 2:STEPS
            step!(st, species, DT)
        end
        ms = 1e3 * cost.time / (STEPS - 1)
        bytes = cost.bytes / (STEPS - 1)
        println((; seed, cell, protons, policy, source, Bz = rms(f.B[3]), ms, bytes))
    end
    first, second = map(run -> run[1].fields, runs)
    println((;
        seed,
        cell,
        protons,
        gap_B = norm3(map(-, first.B, second.B)),
        gap_n = rms(first.n - second.n),
    ))
end

println((; julia = VERSION, threads = Threads.nthreads(), blas = BLAS.get_num_threads()))
foreach(manufactured, (16, 32, 64))
for seed in (17, 43, 101), cell in (0.5, 0.25), protons in (64, 20)
    paired(cell, protons, seed)
end
end
