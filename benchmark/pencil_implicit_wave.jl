# Cold circularly polarized wave with both plasma and vacuum contributions.
# Run from a Julia project with HybridPlasmaPIC, MPI, PencilArrays and
# PencilFFTs on 2, 4 or 8 local MPI ranks. The mesh is fixed across layouts.
using HybridPlasmaPIC, Test
import MPI, PencilArrays, PencilFFTs
ensure_mpi_initialized!()
const COMM = MPI.COMM_WORLD
const RANK = MPI.Comm_rank(COMM)
const RANKS = Int(MPI.Comm_size(COMM))
const N = (9, 9, 9)
const L = (9.0, 4.5, 4.5)
const A = 1 / 16
const K = 2π / L[1]
const LIGHT = 2.0
const W = sqrt(1 + (LIGHT * K)^2)
const TOL = 1e-10
largest(x) = MPI.Allreduce(x, max, COMM)
phase(x, t) = A * cis(K * x - t)
function pair()
    cells = CartesianIndices(N)
    local_ids = (Int(RANK)+1):RANKS:length(cells)
    rows = [ParticleSet{3,Float64}(length(local_ids); q, m = 1) for q in (-1, 1)]
    for r in rows
        for (p, i) in enumerate(local_ids)
            xyz = (Tuple(cells[i]) .- 1) .* (L ./ N)
            for d = 1:3
                r.x[d][p] = xyz[d]
            end
            if r.q < 0
                v = -im * phase(xyz[1], 0) / W
                r.v[2][p], r.v[3][p] = real(v), imag(v)
            end
        end
        r.weight .= 1 / 4
        r.id .= local_ids
    end
    return rows
end

function make()
    g = distributed_fourier_grid(N, L; process_grid = (RANKS, 1))
    p = pair()
    st = distributed_implicit_empic(
        g,
        p;
        mobile = [true, false],
        c = LIGHT,
        nonlinear_atol = TOL,
        nonlinear_rtol = 0,
        memory = 5,
    )
    for (field, scale) in ((st.fields.E, 1), (st.fields.B, im * K / W))
        y, z = map(PencilArrays.global_view, field[2:3])
        for I in CartesianIndices(y)
            v = scale * phase(I[1] - 1, 0)
            y[I], z[I] = real(v), imag(v)
        end
    end
    return init!(st, p)
end

function errors(st, t)
    e = b = u = 0.0
    ey, ez = map(PencilArrays.global_view, st.fields.E[2:3])
    by, bz = map(PencilArrays.global_view, st.fields.B[2:3])
    for I in CartesianIndices(ey)
        mode = phase(I[1] - 1, t)
        e = max(e, abs(complex(ey[I], ez[I]) - mode) / A)
        b = max(b, abs(complex(by[I], bz[I]) - im * K / W * mode) / (A * K / W))
    end
    mobile = st.owners[1]
    for p in eachindex(mobile.id)
        v = complex(mobile.v[2][p], mobile.v[3][p])
        u = max(u, abs(v + im * phase(mobile.x[1][p], t) / W) / (A / W))
    end
    return map(largest, (e, b, u))
end

function trial(h)
    setup = @timed make()
    st = setup.value
    initial = implicit_em_diagnostics(st)
    steps = Int(inv(h))
    MPI.Barrier(COMM)
    run = @timed for _ = 1:steps
        step!(st, st.owners, h)
    end
    service = @timed implicit_em_diagnostics(st)
    d = service.value
    continuum = errors(st, W)
    cayley = errors(st, 2steps * atan(W * h / 2))
    drift = abs(d.total / initial.total - 1)
    @test st.time[] == 1 && st.step[] == steps
    @test d.particle_charge == 0 && d.current_time_offset == -h / 2
    @test maximum(cayley) <= 2e-7
    @test drift <= 2e-8
    # The continuum phase follows neither a pure vacuum curl nor a
    # spatially uniform plasma oscillation. Reversing B is distinct too.
    @test errors(st, LIGHT * K)[1] > 0.1
    @test errors(st, 1.0)[3] > 0.4
    @test errors(st, W + π)[2] > 1.8
    cost = map(
        largest,
        (setup.time, run.time / steps, run.bytes / steps, service.time, Int(Sys.maxrss())),
    )
    RANK == 0 && println((; ranks = RANKS, h, steps, continuum, cayley, drift, cost))
    return continuum
end

@testset "Charged circular wave on $RANKS pencils" begin
    # Compile the solve before comparing the three matched intervals.
    warm = make()
    step!(warm, warm.owners, 1 / 8)
    implicit_em_diagnostics(warm)
    results = map(trial, (1 / 2, 1 / 4, 1 / 8))
    for (j, component) in enumerate((:electric, :magnetic, :velocity))
        e = map(x -> x[j], results)
        orders = log2.((e[1] / e[2], e[2] / e[3]))
        RANK == 0 && println((; component, orders))
        @test all(x -> 1.8 < x < 2.2, orders)
        @test e[end] < 0.01
    end
    if ARGS == ["cost"]
        for _ = 1:5
            GC.gc()
            trial(1 / 8)
        end
    elseif length(ARGS) == 2 && ARGS[1] in ("A", "B")
        # Two MPI jobs in different environments, using the same NEW
        # directory. Their warmup runs overlap, then the timings alternate.
        role = ARGS[1]
        root = ARGS[2]
        function arrived(file)
            limit = time() + 600
            while !isfile(joinpath(root, file))
                time() <= limit || error("paired cost run timed out waiting for the other group")
                sleep(0.05)
            end
        end
        mark(file) = RANK == 0 && touch(joinpath(root, file))
        MPI.Barrier(COMM)
        mark("ready" * role)
        arrived("readyA")
        arrived("readyB")
        for (i, who) in enumerate("ABBAABBABAAB")
            i > 1 && arrived("pass" * string(i - 1))
            if string(who) == role
                GC.gc()
                MPI.Barrier(COMM)
                trial(1 / 8)
                MPI.Barrier(COMM)
                mark("pass" * string(i))
            end
        end
        arrived("pass12")
    elseif !isempty(ARGS)
        error("use no arguments, cost, A directory or B directory")
    end
    MPI.Barrier(COMM)
end
