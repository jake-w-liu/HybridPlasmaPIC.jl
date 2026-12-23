# Time of complete runs against their error, for the implicit models and their explicit partners.
#
#   julia --startup-file=no --threads=1 --project=. benchmark/implicit_time_to_error.jl
#
# Both partners use the same grid, particles, shapes and derivatives, so they approach the same
# solution when the step shrinks. The reference is an explicit run with much shorter steps. A
# method with a stated order must have it from its last step but one to its last, or the script
# fails at its end. An error is the root mean square of the difference, relative to the change of
# the field during the run. In the periodic boxes it counts waves of at least a third of the
# length. Times are observations without a gate. They are the shortest of three runs without the
# setup.
#
# hybrid: waves of the length of the box, which needs steps far beyond the period of the
#   shortest whistlers. The explicit model divides the step of the magnetic field into parts of
#   a fixed length near the limit of stability. The noise of the particles also excites the
#   shortest waves, whose phase no long step follows, so no order is expected at small errors.
# quiet hybrid: the same waves in cold ions at equal distances, which make no noise. This
#   measures the order.
# electromagnetic: a plasma oscillation across a magnetic field, with light that crosses many
#   cells in one implicit step.
# shock: one step of the resistive field in the 3-D shock, whose diffusion is stiff.
module ImplicitTimeToError
using HybridPlasmaPIC, LinearAlgebra, Printf
using Random: Xoshiro, randn!
const H = HybridPlasmaPIC

# The implicit electromagnetic model needs an odd number of cells.
const CELLS, LENGTH, PER_CELL = 63, 8.0, 16
const K = 2pi / LENGTH
const STEEPEST = (CELLS ÷ 2) * K # The largest wave number of the grid.
const LIGHT = 8.0
const TARGETS = (1e-1, 1e-2, 1e-3)
const REPEATS = 3

# Markers at equal distances, so the density is uniform at the start.
function markers(q)
    ps = ParticleSet{1,Float64}(PER_CELL * CELLS; q, m = 1.0)
    count = length(ps.weight)
    ps.x[1] .= ((1:count) .- 0.5) .* (LENGTH / count)
    foreach(v -> fill!(v, 0.0), ps.v)
    fill!(ps.weight, LENGTH / count)
    return ps
end

# Every start returns the operation, the field to compare and the reports of the solver. `phase`
# is the largest phase of a wave in one part of an explicit step.
function hybrid(steps; phase = 1.5, thermal_speed = 0.1, options...)
    g, ions, dt = FourierGrid((CELLS,), (LENGTH,)), markers(1.0), 2.0 / steps
    rng = Xoshiro(1)
    foreach(v -> (randn!(rng, v); v .*= thermal_speed), ions.v)
    model = HybridModel(IsothermalElectrons(0.5); nfloor = 0.01)
    species, explicit = [ions], isempty(options)
    st = if explicit
        HybridStepper(g, model, CIC(), length(ions.weight))
    else
        ImplicitHybridStepper(g, model, CIC(), species; options...)
    end
    angles = [K * LENGTH * (i - 1) / CELLS for i = 1:CELLS]
    st.fields.B[1] .= 1
    st.fields.B[2] .= cos.(angles) ./ 10
    st.fields.B[3] .= sin.(angles) ./ 10
    init!(st, species)
    # Runge-Kutta steps are stable up to 2.8 over the frequency B*k^2/n of the shortest wave. Its
    # value here is k^2 before the noise and the wave change B/n.
    NB = ceil(Int, dt * STEEPEST^2 / phase)
    reports = []
    function advance()
        for _ = 1:steps
            explicit ? step!(st, species, dt; NB) : step!(st, species, dt)
            explicit || push!(reports, st.last_report)
        end
    end
    return advance, st.fields.B, reports
end

function electromagnetic(steps; options...)
    g, species = FourierGrid((CELLS,), (LENGTH,)), [markers(-1.0), markers(1.0)]
    electrons, dt, explicit = first(species), 4.0 / steps, isempty(options)
    electrons.v[1] .= cos.(K .* electrons.x[1]) ./ 10
    mobile = [true, false]
    st = if explicit
        EMPIC(g, species; c = LIGHT, mobile)
    else
        ImplicitEMPICStepper(g, CIC(), species; c = LIGHT, mobile, options...)
    end
    fields = explicit ? st : st.fields
    fill!(fields.B[3], 0.5)
    explicit ? init_empic!(st, species) : init!(st, species)
    reports = []
    function advance()
        for _ = 1:steps
            explicit ? step_empic!(st, species, dt) : step!(st, species, dt)
            explicit || push!(reports, st.last_report)
        end
    end
    return advance, fields.E, reports
end

# Here `parts` divides the step of the field.
function shock(parts; field_method)
    sh, ps = H._load_shock3d(;
        MA = 3,
        nx = 48,
        ny = 15,
        nz = 15,
        Lx = 12,
        Ly = 3.75,
        Lz = 3.75,
        η = 1.0,
        db_turb = 0.1,
    )
    cn_workspace = field_method === :cn ? ShockCNWorkspace(sh, ps) : nothing
    advance() = step_shock3d!(sh, ps, 0.1; NB = parts, field_method, cn_workspace)
    return advance, sh.B, []
end

distance(F, G) = sqrt(sum(sum(abs2, f .- g) for (f, g) in zip(F, G)))

# The Fourier coefficients of the mean and of the three longest waves.
function long_waves(F)
    phase(i, m) = cispi(-2 * m * (i - 1) / CELLS)
    return map(f -> [sum(f[i] * phase(i, m) for i = 1:CELLS) for m = 0:3], F)
end

# The fields before and after a run, the shortest time and the mean work of one implicit step.
function observe(start, count; options...)
    seconds, opening, field, work = Inf, nothing, nothing, ""
    for _ = 1:REPEATS
        advance, F, reports = start(count; options...)
        opening = map(copy, F)
        seconds = min(seconds, @elapsed advance())
        field = F
        isempty(reports) && continue
        mean(name) = sum(report -> getproperty(report, name), reports) / length(reports)
        work = @sprintf(
            "%.1f Newton, %.1f Krylov, %.1f residuals per step",
            mean(:newton_iterations),
            mean(:linear_iterations),
            mean(:residual_evaluations)
        )
    end
    return (; opening, field, seconds, work)
end

# `part` selects what the errors count. Return the methods that miss their order.
function campaign(name, start, part, reference, methods)
    missed = String[]
    count, options = reference
    exact = observe(start, count; options...)
    all(f -> all(isfinite, f), exact.field) || error("the reference of $name is not finite")
    scale = distance(part(exact.field), part(exact.opening))
    println("== ", name, ", reference with ", count, " parts in ", exact.seconds, " s")
    for (method, order, counts, options) in methods
        runs = NamedTuple{(:count, :error, :seconds),Tuple{Int,Float64,Float64}}[]
        for count in counts
            result = try
                observe(start, count; options...)
            catch err
                err isa InterruptException && rethrow()
                println(method, ", ", count, " parts refused: ", first(sprint(showerror, err), 200))
                continue
            end
            deviation = distance(part(result.field), part(exact.field)) / scale
            push!(runs, (; count, error = deviation, result.seconds))
            @printf("%s, %d parts: error %.3e in %.4f s", method, count, deviation, result.seconds)
            println(isempty(result.work) ? "" : ", " * result.work)
            flush(stdout)
        end
        for target in TARGETS
            seconds = [run.seconds for run in runs if run.error <= target]
            least = isempty(seconds) ? "not reached" : @sprintf("%.4f s", minimum(seconds))
            println(method, ", error below ", target, ": ", least)
        end
        order === nothing && continue
        if length(runs) < 2
            push!(missed, "$name with $method has fewer than two runs")
            continue
        end
        orders = map(runs[1:(end-1)], runs[2:end]) do coarse, fine
            log(coarse.error / fine.error) / log(fine.count / coarse.count)
        end
        println(method, ": orders ", join((@sprintf("%.2f", value) for value in orders), ", "))
        measured = last(orders)
        abs(measured - order) <= 0.5 || push!(missed, "$name with $method has the order $measured")
    end
    return missed
end

function main()
    steps, loose = (4, 8, 16, 32, 64, 128, 256, 512), (; nonlinear_rtol = 1e-5)
    missed = campaign(
        "hybrid",
        hybrid,
        long_waves,
        (8192, (; phase = 0.1)),
        [
            ("explicit", nothing, (steps..., 1024, 2048), (;)),
            ("implicit", nothing, steps, (; preconditioner = :identity)),
            ("implicit, Hall and advection", nothing, steps, (; preconditioner = :hall_advection)),
            (
                "implicit, Hall and advection, tolerance 1e-5",
                nothing,
                steps,
                (; preconditioner = :hall_advection, loose...),
            ),
        ],
    )
    quiet = (; thermal_speed = 0)
    quiet_methods = [
        ("explicit", nothing, (steps..., 1024, 2048), quiet),
        ("implicit, Hall", 2, steps, (; preconditioner = :hall, quiet...)),
    ]
    reference = (8192, (; phase = 0.1, quiet...))
    append!(missed, campaign("quiet hybrid", hybrid, long_waves, reference, quiet_methods))
    # The explicit step must stay below 2/(c*k), which is 390 steps.
    steps, solver = (8, 16, 32, 64, 128, 256, 512), (; max_linear = 1000)
    electromagnetic_methods = [
        ("explicit", nothing, (400, 800, 1600), (;)),
        ("implicit", 2, steps, solver),
        ("implicit, tolerance 1e-5", nothing, steps, (; solver..., loose...)),
    ]
    append!(
        missed,
        campaign(
            "electromagnetic",
            electromagnetic,
            long_waves,
            (8192, (;)),
            electromagnetic_methods,
        ),
    )
    parts = (1, 2, 4, 8, 16, 32, 64)
    shock_methods = [
        ("Runge-Kutta", nothing, parts, (; field_method = :rk4)),
        ("Crank-Nicolson", 2, parts, (; field_method = :cn)),
    ]
    append!(
        missed,
        campaign("shock", shock, identity, (1024, (; field_method = :rk4)), shock_methods),
    )
    isempty(missed) || error(join(missed, "; "))
    return nothing
end

end
ImplicitTimeToError.main()
