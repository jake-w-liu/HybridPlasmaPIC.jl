# julia --startup-file=no --threads=1 --project=. benchmark/implicit_pec_wave.jl
#
# A symmetric sheet of electrons between conducting plates on [0,2]. Its triangular
# density has unit integral and half width 1/2. Set m = c = 1 and q = -1. Reflection
# about x = 1 gives odd Ex and Bz and even Ey. The normal force on every marker
# vanishes. The transverse current still changes the magnetic and electric fields.
#
# For interior nodal electric fields e, cell magnetic fields b, dual widths d,
# cell widths h and cloud integrals s, the equations reduce to
#
#   de_i/dt = -(b_i - b_{i-1})/d_i + s_i v/d_i
#   db_i/dt = -(e_{i+1} - e_i)/h_i
#   dp/dt   = -dot(s,e)
#
# The stored momentum per unit mass p gives v = p or p/sqrt(1+p^2).
# Hold space fixed for the temporal study and the four midpoint steps fixed for
# mesh refinement. Only the loading study introduces random velocity samples.
module ImplicitPECWave
using HybridPlasmaPIC, Test, LinearAlgebra, Random

const A = 1 / 2
const TEND = 1 / 2
const TOL = 512eps(Float64)
const SHAPE = YeeTriangularCloud(A)
nodes(mult) = vcat(
    collect(range(0.0, 3 / 8; length = mult + 1))[1:end-1],
    collect(range(3 / 8, 1.0; length = mult + 1))[1:end-1],
    [1.0],
    collect(range(1.0, 13 / 8; length = mult + 1))[2:end],
    collect(range(13 / 8, 2.0; length = mult + 1))[2:end],
)
electric(x) = sinpi(x / 2)
density(x) = max(0, 1 - abs(x - 1) / A) / A
# Integrate the product of a linear shape and each linear piece of the density.
# Simpson quadrature is exact here after cutting every cell at the cloud knots.
function shapes(x)
    s = zeros(length(x))
    for i = 1:length(x)-1
        l, r = x[i], x[i+1]
        knots = [l; filter(y -> l < y < r, [1 - A, 1.0, 1 + A]); r]
        for (a, b) in zip(knots, knots[2:end])
            for (t, weight) in ((a, 1), ((a + b) / 2, 4), (b, 1))
                value = weight * density(t) * (b - a) / 6
                s[i] += value * (r - t) / (r - l)
                s[i+1] += value * (t - l) / (r - l)
            end
        end
    end
    @assert abs(sum(s) - 1) <= 4eps(Float64)
    s
end
function system(x; initial = 0.0, sign = 1.0, replace_metric = false)
    h, s = diff(x), shapes(x)
    replace_metric && fill!(h, 2 / length(h))
    d = (h[1:end-1] + h[2:end]) / 2
    n = length(h)
    M = zeros(2n, 2n)
    for j = 1:n-1
        M[j, n+j-1] = 1 / d[j]
        M[j, n+j] = -1 / d[j]
        M[n+j-1, j] = -1 / h[j]
        M[n+j, j] = 1 / h[j+1]
        M[j, end] = sign * s[j+1] / d[j]
        M[end, j] = -s[j+1]
    end
    y = [electric.(x[2:end-1]); zeros(n); initial]
    return M, y, d
end
energy(p, rel) = rel ? p^2 / (sqrt(1 + p^2) + 1) : p^2 / 2
speed(p, rel) = rel ? p / sqrt(1 + p^2) : p
function relativistic_reference(M, y, steps)
    h = TEND / steps
    function rhs(y)
        z = copy(y)
        z[end] = speed(y[end], true)
        M * z
    end
    for _ = 1:steps
        a = rhs(y)
        b = rhs(y + h * a / 2)
        c = rhs(y + h * b / 2)
        d = rhs(y + h * c)
        y = y + (h / 6) * (a + 2b + 2c + d)
    end
    return y
end

# Solve the diagonal continuum Maxwell system and its one particle
# response in a sine expansion at exactly the same midpoint times.
# Odd sine modes have unit squared norm, frequency k*pi/2 and form factor
# sin(k*pi/2)*sinc(k*A/4)^2. Eliminate each magnetic coefficient and solve the
# remaining scalar midpoint equation for particle momentum.
function continuum(steps, modes)
    k = (1:2:modes)
    l = (pi / 2) .* k
    s = sinpi.(k ./ 2) .* sinc.(k .* (A / 4)) .^ 2
    e, b, p = zeros(length(k)), zeros(length(k)), 0.0
    e[1] = 1.0
    tau = TEND / (2steps)
    D = inv.(1 .+ (tau .* l) .^ 2)
    for _ = 1:steps
        free = D .* (e + tau .* l .* b)
        pmid = (p - tau * dot(s, free)) / (1 + tau^2 * dot(s, D .* s))
        emid = free + (tau * pmid) .* D .* s
        b -= 2tau .* l .* emid
        e = 2emid - e
        p = 2pmid - p
    end
    return (e[1], p)
end
function setup(x; rel = false, fraction = nothing, sub = 1, draws = nothing)
    g = NonuniformYeeGrid(x)
    np = draws !== nothing ? length(draws) : isnothing(fraction) ? 1 : 2
    p = ParticleSet{1,Float64}(np; q = -1, m = 1)
    p.x[1] .= 1.0
    if draws !== nothing
        p.weight .= 1 / np
        p.v[2] .= ifelse.(draws, 0.5, -0.5)
    elseif fraction === nothing
        p.weight .= 1.0
    else
        p.weight .= (fraction, 1 - fraction)
        p.v[2] .= (0.5, -0.5)
    end
    species = [p]
    st = ImplicitYeeEMPICStepper(
        g,
        species;
        shape = SHAPE,
        c = 1.0,
        kinematics = rel ? :relativistic : :nonrelativistic,
        subcycles = sub,
        nonlinear_atol = TOL,
        nonlinear_rtol = 0.0,
        memory = 60,
    )
    st.fields.E[2] .= electric.(x)
    init!(st, species)
    return st, species
end
function advance(
    x,
    steps;
    rel = false,
    fraction = nothing,
    h = TEND / steps,
    sub = 1,
    draws = nothing,
)
    st, species = setup(x; rel, fraction, sub, draws)
    initial = fraction === nothing ? 0.0 : fraction - 0.5
    M, dense, d = system(x; initial)
    transition = (I - h * M / 2) \ (I + h * M / 2)
    before = implicit_yee_em_diagnostics(st)
    p = only(species)
    y = copy(dense)
    peak = 0.0
    for _ = 1:steps
        prev = y[end]
        step!(st, species, h)
        diag = implicit_yee_em_diagnostics(st)
        report = rel ? diag.last_report.solve : diag.last_report
        y = [st.fields.E[2][2:end-1]; st.fields.B[3]; dot(p.weight, p.v[2])]
        @test maximum(abs, p.x[1] .- 1.0) <= 2e-9
        @test maximum(abs, p.v[1]) <= 2e-9
        @test abs(diag.total - before.total) <= 2e-9
        @test maximum(abs, Float64.(diag.surface_charge) .- 0.5) <= 2e-9
        @test abs(diag.conductor_charge_balance) <= 256eps()
        @test max(report.gauss, report.continuity, diag.gauss) <= 256eps()
        @test iszero(report.curl_adjoint_work) && iszero(report.defects[2])
        @test maximum(report.exact_residuals) <= TOL
        gain = energy(y[end], rel) - energy(prev, rel)
        for value in
            (report.delta_kinetic, -report.delta_field, report.current_work, report.particle_work)
            @test abs(Float64(value) - gain) <= 2e-9
        end
        if !rel
            dense = transition * dense
            peak = max(peak, maximum(abs, y - dense))
            @test peak <= 2e-9
        end
    end
    return y, rel ? nothing : peak
end
function discrepancies(y, z)
    n = length(y) ÷ 2
    (maximum(abs, y[1:n-1] - z[1:n-1]), maximum(abs, y[n:2n-1] - z[n:2n-1]), abs(y[end] - z[end]))
end
function orders(what, errors, limits)
    observed = map((a, b) -> log2.(a ./ b), errors[1:end-1], errors[2:end])
    println((; what, errors, observed, limits))
    flush(stdout)
    @test all(row -> all(v -> limits[1] <= v <= limits[2], row), observed)
end
function time_study()
    x = nodes(1)
    M, y, _ = system(x)
    ref = exp(TEND * M) * y
    relref = relativistic_reference(M, y, 4096)
    @test maximum(abs, relref - relativistic_reference(M, y, 2048)) < 2e-11
    for kw in ((; sign = -1.0), (; sign = 0.0), (; replace_metric = true))
        bad, _, _ = system(x; kw...)
        distance = maximum(abs, exp(TEND * bad) * y - ref)
        println((; kw, distance))
        @test distance > 0.01
    end
    for rel in (false, true), sub in (1, 2)
        err = map([4, 8, 16]) do steps
            result, peak = advance(x, steps; rel, sub)
            println((; rel, sub, steps, peak))
            flush(stdout)
            discrepancies(result, rel ? relref : ref)
        end
        orders((; rel, sub), err, (1.8, 2.2))
    end
end
function mesh_study()
    ref = continuum(4, 2048)
    @test maximum(abs, ref .- continuum(4, 1024)) < 1e-10
    err = map([4, 8, 16]) do m
        x = nodes(m)
        y, peak = advance(x, 4)
        _, y0, d = system(x)
        projection = sum(d .* y[eachindex(d)] .* y0[eachindex(d)])
        println((; mesh = length(x) - 1, projection, velocity = y[end], ref, peak))
        flush(stdout)
        abs.((projection, y[end]) .- ref)
    end
    orders(:mesh, err, (1.75, 2.25))
end
# All markers feel the same transverse acceleration. Their velocity differences
# stay fixed and the mean obeys the single-sheet equations. Use the sampled
# frequencies of the two velocities as weights. Verify the first sample at every
# size with a separate equal-weight marker for every draw.
function loading_study()
    x = nodes(1)
    M, y, _ = system(x)
    h = 1 / 4
    step = (I - h * M / 2) \ (I + h * M / 2)
    equilibrium = (step*y)[2]
    response = step[2, end]
    @test abs(response) > 0.01
    seen = Dict{Float64,Vector{Float64}}()
    errors = map([16, 64, 256]) do m
        N = 48
        samples = map(1:N) do k
            gen = Xoshiro(0x18f14 + k + 1000m)
            draws = rand(gen, Bool, m)
            fraction = count(draws) / m
            state = get!(seen, fraction) do
                first(advance(x, 1; fraction, h))
            end
            if k == 1
                full, _ = advance(x, 1; fraction, h, draws)
                @test maximum(abs, full - state) <= 2e-9
            end
            (state[2] - equilibrium) / response
        end
        mean = sum(samples) / N
        second = sum(abs2, samples) / N
        # For m draws of ±1/2, Var(mean^2) = (2-2/m) Var(mean)^2.
        variance = 1 / (4m)
        zmean = mean / sqrt(variance / N)
        zsecond = (second - variance) / (variance * sqrt((2 - 2 / m) / N))
        println((; m, N, mean, second, zmean, zsecond, unique_cases = length(seen)))
        flush(stdout)
        @test maximum(abs, (zmean, zsecond)) < 3.5
        sqrt(second)
    end
    exponent = log(errors[1] / errors[end]) / log(256 / 16)
    println((; errors, exponent))
    @test 0.25 <= exponent <= 0.75
end
function resources()
    x = nodes(1)
    mktempdir() do dir
        for run = 0:3
            raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
            init = @timed setup(x; rel = true, sub = 2)
            st, species = init.value
            evolve = @timed step!(st, species, 1 / 8)
            diagnose = @timed implicit_yee_em_diagnostics(st)
            save = @timed save_checkpoint(raw, st, species)
            archive = @timed archive_run(arc, st, species; rng_seed = 18034)
            a, pa = setup(x; rel = true, sub = 2)
            b, pb = setup(x; rel = true, sub = 2)
            readraw = @timed load_checkpoint!(a, pa, raw)
            readarchive = @timed load_archive!(b, pb, arc)
            for (model, population) in ((st, species), (a, pa), (b, pb))
                step!(model, population, 1 / 8)
            end
            for (model, population) in ((a, pa), (b, pb))
                @test isequal(st.fields.E, model.fields.E) && isequal(st.fields.B, model.fields.B)
                @test isequal(st.J, model.J) && isequal(st.charge_np1, model.charge_np1)
                @test isequal(only(species).v, only(population).v)
                @test isequal(st.orbit_phase.positions, model.orbit_phase.positions)
                for key in (:opening_time, :opening, :velocity, :solution)
                    @test isequal(
                        getfield(st.orbit_phase.interval, key),
                        getfield(model.orbit_phase.interval, key),
                    )
                end
                @test isequal(st.orbit_phase.interval.fields.E, model.orbit_phase.interval.fields.E)
                @test isequal(st.orbit_phase.interval.fields.B, model.orbit_phase.interval.fields.B)
                @test isequal(st.time[], model.time[]) && st.step[] == model.step[]
                for key in (:kinetic_before, :kinetic_after, :kinetic_change_error_bound)
                    @test isequal(getfield(st.last_report, key), getfield(model.last_report, key))
                end
                for key in fieldnames(typeof(st.last_report.solve))
                    @test isequal(
                        getfield(st.last_report.solve, key),
                        getfield(model.last_report.solve, key),
                    )
                end
            end
            stats = map(
                x -> (ms = round(x.time * 1000; digits = 3), bytes = x.bytes),
                (; init, evolve, diagnose, save, archive, readraw, readarchive),
            )
            println((;
                run,
                stats,
                peak_rss = Sys.maxrss(),
                raw = filesize(raw),
                arc = filesize(arc),
            ))
            flush(stdout)
        end
    end
end
@testset "Nonuniform coupled PEC" begin
    @testset "time" time_study()
    @testset "mesh" mesh_study()
    @testset "loading" loading_study()
    @testset "persistence and cost" resources()
end
end
