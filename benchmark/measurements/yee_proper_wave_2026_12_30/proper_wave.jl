# Run proper_reference.py first. Use 2 for the time study or 3 for the held-out
# seam and restart study. See PLAN.md for the equations and frozen budgets.
module ImplicitYeeProperWave
using HybridPlasmaPIC, LinearAlgebra, Test

const C = 0.5
const DX = (1.0, 2.0, 0.5)
const WIDTH = (3 / 8, 3 / 2, 1 / 8)
const TOL = 512eps()
const LEGS = (1, 2)

function read_reference()
    rows = Dict{Tuple{Int,Int},NamedTuple}()
    for row in readlines(joinpath(@__DIR__, "proper_reference.txt"))[2:end]
        words = split(row)
        n, k = parse.(Int, words[1:2])
        a, e, ue, ui, ze, zi, j, kinetic, gain = parse.(Float64, words[3:end])
        rows[(n, k)] = (; a, e, u = (ue, ui), z = (ze, zi), j, kinetic, gain)
    end
    @assert length(rows) == 29
    return rows
end

const TABLE = read_reference()
polarity(i) = iseven(i[1] + i[2]) ? 1 : -1
function start(i, d, s)
    offset = if d == 3
        polarity(i) * (s == 1 ? -1 : 1) < 0 ? 1 / 32 : 15 / 32
    else
        0.0
    end
    return (i[d] - 1) * DX[d] + offset
end

function timed(f, stage, D, n, k)
    r = @timed f()
    println((; D, n, k, stage, r.time, r.bytes, peak_rss = Sys.maxrss()))
    flush(stdout)
    return r.value
end

function setup(::Val{D}) where {D}
    n = ntuple(_ -> 2, D)
    g = YeeGrid(n, ntuple(d -> 2 * DX[d], D); boundaries = ntuple(_ -> :periodic, D))
    ps = [ParticleSet{D,Float64}(prod(n); q, m) for (q, m) in ((-1, 1), (1, 2))]
    for (s, p) in enumerate(ps), (k, i) in enumerate(CartesianIndices(n))
        p.weight[k] = prod(g.dx)
        p.id[k] = k + (s - 1) * prod(n)
        p.tag[k] = s
        for d = 1:D
            p.x[d][k] = start(i, d, s)
        end
    end
    st = ImplicitYeeEMPICStepper(
        g,
        ps;
        shape = ntuple(d -> YeeTriangularCloud(WIDTH[d]), D),
        c = C,
        kinematics = :relativistic,
        subcycles = LEGS,
        preconditioner = :vacuum_maxwell,
        nonlinear_atol = TOL,
        nonlinear_rtol = 0.0,
    )
    for i in CartesianIndices(n)
        st.fields.E[3][i] = 2 * polarity(i)
    end
    return init!(st, ps)
end

function history(st)
    p, r = st.orbit_phase, st.last_report
    o = p.interval
    return (
        st.time[],
        st.step[],
        st.last_dt[],
        st.fields.E,
        st.fields.B,
        st.J,
        st.charge_n,
        st.charge_np1,
        map(s -> (s.x, s.v, s.weight, s.id, s.tag, s.q, s.m), st.owners),
        p.positions,
        o.opening_time,
        o.opening,
        o.velocity,
        o.fields.E,
        o.fields.B,
        o.solution,
        ntuple(i -> getfield(r.solve, i), fieldcount(typeof(r.solve))),
        r.kinetic_before,
        r.kinetic_after,
        r.kinetic_change_error_bound,
    )
end

function restore(st, n, k)
    mktempdir() do dir
        raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
        timed(() -> save_checkpoint(raw, st, st.owners), :save, 3, n, k)
        timed(() -> archive_run(archive, st, st.owners; rng_seed = 17), :archive, 3, n, k)
        a, b = setup(Val(3)), setup(Val(3))
        timed(() -> load_checkpoint!(a, a.owners, raw), :load, 3, n, k)
        timed(() -> load_archive!(b, b.owners, archive), :load_archive, 3, n, k)
        @test isequal(history(a), history(st)) && isequal(history(b), history(st))
        return (a, b)
    end
end

function discrepancy(st, ref, D, final)
    peak = total = 0.0
    seams = zeros(Int, 2, 2)
    for (j, i) in enumerate(CartesianIndices(st.g.n))
        sign = polarity(i)
        for c = 1:3
            de = st.fields.E[c][i] - (c == 3 ? sign * ref.e : 0.0)
            db = st.fields.B[c][i] - sign * (ref.a, -2 * ref.a, 0.0)[c]
            dj = st.J[c][i] - (c == 3 ? sign * ref.j : 0.0)
            peak = max(peak, abs(de), abs(db), abs(dj))
            total += de^2 + (C * db)^2
            for (s, p) in enumerate(st.owners)
                du = p.v[c][j] - (c == 3 ? sign * ref.u[s] : 0.0)
                total += p.m * du^2
                peak = max(peak, abs(du))
            end
        end
        for (s, p) in enumerate(st.owners), d = 1:D
            x = start(i, d, s) + (d == 3 ? sign * ref.z[s] : 0.0)
            shift = p.x[d][j] - x
            peak = max(peak, abs(rem(shift, st.g.L[d], RoundNearest)))
            @test 0 <= p.x[d][j] < st.g.L[d]
            if d == 3 && abs(shift) > st.g.L[d] / 2
                seams[s, shift < 0 ? 1 : 2] += 1
            end
        end
    end
    if D == 3 && final
        @test all(>(0), seams)
    end
    return peak, sqrt(total / prod(st.g.n))
end

function measure(D, n)
    h = 1 / n
    st = timed(() -> setup(Val(D)), :build, D, n, 0)
    volume = prod(st.g.L)
    peak = 0.0
    for k = 1:n
        copies = D == 3 && k == n ? restore(st, n, k - 1) : ()
        timed(() -> step!(st, st.owners, h), :solve, D, n, k)
        for other in copies
            step!(other, other.owners, h)
            @test isequal(history(other), history(st))
        end
        d = timed(() -> implicit_yee_em_diagnostics(st), :diagnose, D, n, k)
        ref = TABLE[(n, k)]
        r = d.last_report.solve
        @test st.time[] == r.time == k * h && st.step[] == r.step == k
        @test d.orbit_subcycles == LEGS && d.kinematics === :relativistic_proper_velocity
        @test maximum(r.exact_residuals) <= TOL
        @test maximum((d.gauss, d.magnetic_gauss, r.gauss, r.continuity)) <= 256eps()
        @test iszero(d.charge) && iszero(r.defects[2]) && iszero(r.curl_adjoint_work)
        @test r.energy_change == sum(r.defects)
        @test d.kinetic_bounds == d.last_report.kinetic_after
        physical = first(discrepancy(st, ref, D, k == n))
        works =
            (r.delta_kinetic, -r.delta_field, r.particle_work, r.exact_current_work, r.current_work)
        discrepancy_work = maximum(w -> abs(Float64(w) / volume - ref.gain), works)
        charge = Float64(maximum(abs, st.charge_np1)) / prod(st.g.dx)
        peak = max(
            peak,
            physical,
            discrepancy_work,
            charge,
            abs(d.kinetic / volume - ref.kinetic),
            abs(d.total / volume - 2),
        )
        @test peak <= 128 * k * TOL
        @test peak <= 32 * k * TOL
    end
    error = last(discrepancy(st, TABLE[(0, 0)], D, false))
    println((; D, n, peak, error))
    return error
end

@assert VERSION >= v"1.13" && Threads.nthreads() == BLAS.get_num_threads() == 1
@assert isempty(ARGS) || (length(ARGS) == 1 && ARGS[1] in ("2", "3"))
println((; VERSION, path = pathof(HybridPlasmaPIC), cpu = Sys.CPU_NAME, TOL, LEGS))
@testset "Oblique relativistic mode with unequal orbit counts" begin
    if isempty(ARGS) || only(ARGS) == "2"
        errors = map(n -> measure(2, n), (4, 8, 16))
        orders = ntuple(i -> log2(errors[i] / errors[i+1]), 2)
        println((; errors, orders))
        @test all(p -> 1.85 <= p <= 2.15, orders) && errors[end] < 0.005
        @test all(p -> 1.9 <= p <= 2.1, orders)
    end
    if isempty(ARGS) || only(ARGS) == "3"
        measure(3, 4)
    end
end
end
