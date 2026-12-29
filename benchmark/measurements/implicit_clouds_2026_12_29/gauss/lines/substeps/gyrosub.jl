using HybridPlasmaPIC, Test, MPI, PencilArrays, PencilFFTs, LinearAlgebra
include(joinpath(pwd(), "test", "support", "pencil_fields.jl"))
const COMM = MPI.COMM_WORLD
const H = HybridPlasmaPIC
const SIZE = (5, 5, 5)
const CELL = CartesianIndices(SIZE)
const Q = Rational{BigInt}
const MOL = ((-2, 3, (1 // 4, 3 // 4)), (1, 2, (1 // 2, 1 // 4, 3 // 4)), (1, 1, (1 // 2,)))
const FIELD = Q[1//4, -1//2, 3//8]
const VELS = (Q[-1//2, 9//4, 1//4], Q[3//8, -5//4, 1//2], zeros(Q, 3))
const MAGNETIC = Q[1//8, -1//4, 1//2]
const IDMAT = Matrix{Q}(I, 9, 9)
@assert startswith(pathof(H), pwd()) && VERSION >= v"1.13"
@assert Threads.nthreads() == 1 && BLAS.get_num_threads() == 1 && MPI.Comm_size(COMM) == 2
function p(args...)
    RANK == 0 || return
    println(args...)
    flush(stdout)
end
p((VERSION, pathof(H), Threads.nthreads(), BLAS.get_num_threads()))
function phase_matrix()
    A = zeros(Q, 9, 9)
    for (s, (q, m, w)) in enumerate(MOL[1:2])
        for i = 1:3
            A[i, 3s+i] = -q * sum(w)
            A[3s+i, i] = q // m
            j, k = mod1(i + 1, 3), mod1(i + 2, 3)
            A[3s+i, 3s+j] = q // m * MAGNETIC[k]
            A[3s+i, 3s+k] = -q // m * MAGNETIC[j]
        end
    end
    A
end
initial() = (z = vcat(FIELD, VELS[1], VELS[2]), offsets = zeros(Q, 6), t = zero(Q))
function reference(old, h)
    W = h * phase_matrix() / 2
    z = (IDMAT - W) \ ((IDMAT + W) * old.z)
    mid = (old.z + z) / 2
    J = (old.z[1:3] - z[1:3]) / h
    energy = h * dot(mid[1:3], J) * prod(SIZE) / 8
    (z = z, offsets = old.offsets + h * mid[4:9], t = old.t + h, J = J, work = energy)
end
function seed(s, i, j, d)
    dx = mod(2j + 3s + d, 8) // 8
    (CELL[i][d] - 1 + dx) / 2
end
function build(T, layout, shape, cycles, turns, forcing; empty = false)
    g = distributed_fourier_grid(SIZE, T.(SIZE ./ 2); process_grid = layout)
    species = ParticleSet{3,T}[]
    for (s, (q, m, weights)) in enumerate(MOL)
        ps = ParticleSet{3,T}(empty || RANK != 0 ? 0 : length(CELL) * length(weights); q, m)
        for k in eachindex(ps.id)
            i, j = mod1(k, length(CELL)), cld(k, length(CELL))
            ps.id[k] = k
            ps.tag[k] = 10s + j
            ps.weight[k] = weights[j] / 8
            for d = 1:3
                ps.x[d][k] = seed(s, i, j, d)
                ps.v[d][k] = VELS[s][d]
            end
        end
        push!(species, ps)
    end
    tol = T === Float32 ? T(128eps(T)) : T(1e-11)
    st = distributed_implicit_empic(
        g,
        species;
        c = 2,
        shape,
        mobile = [true, true, false],
        nonlinear_rtol = zero(T),
        nonlinear_atol = tol,
        reduce_turns = turns,
        component_forcing = forcing,
        n_sub = cycles,
    )
    if !empty
        for d = 1:3
            fill!(parent(st.fields.E[d]), FIELD[d])
            fill!(parent(st.fields.B[d]), MAGNETIC[d])
        end
        init!(st, species)
    end
    st
end
function validate(st, ref, clock)
    T = typeof(st.c)
    d = implicit_em_diagnostics(st)
    r = d.last_report
    e = 0.0
    for (fields, goal) in (
        (st.fields.E, ref.z[1:3]),
        (st.fields.B, MAGNETIC),
        (st.fields.J, ref.J),
        (st.fields.Jraw, ref.J),
    )
        for k = 1:3
            e = max(e, maximum(a -> abs(a - Float64(goal[k])), parent(fields[k])))
        end
    end
    v, x = 0.0, 0.0
    for (s, ps) in enumerate(st.owners)
        @test MPI.Allreduce(length(ps.id), +, COMM) == length(CELL) * length(MOL[s][3])
        for k in eachindex(ps.id)
            i, j = mod1(Int(ps.id[k]), length(CELL)), cld(Int(ps.id[k]), length(CELL))
            @test ps.tag[k] == 10s + j && ps.weight[k] == MOL[s][3][j] / 8
            for d = 1:3
                u0 = s == 3 ? zero(Q) : ref.z[3s+d]
                dx = s == 3 ? zero(Q) : ref.offsets[3(s-1)+d]
                x0 = mod(seed(s, i, j, d) + dx, 5 // 2)
                v = max(v, abs(ps.v[d][k] - Float64(u0)))
                x = max(x, abs(mod(ps.x[d][k] - Float64(x0) + 1.25, 2.5) - 1.25))
            end
        end
    end
    e, v, x = map(q -> MPI.Allreduce(q, max, COMM), (e, v, x))
    work =
        maximum(
            q -> Float64(abs(q - ref.work)),
            (r.current_work, r.raw_work, r.particle_work, r.delta_kinetic, -r.delta_field),
        ) / prod(SIZE) * 8
    p((;
        T,
        shape = typeof(st.shape),
        cycles = st.n_sub,
        step = st.step[],
        e,
        v,
        x,
        work,
        tol = r.tolerance,
        gauss = r.gauss,
        cont = r.continuity,
        mag = r.magnetic_divergence,
    ))
    @test max(e, v, x, work) <= 32r.tolerance
    @test max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <= r.tolerance
    @test max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps(T)
    @test r.delta_field + r.delta_kinetic == r.energy_change == sum(r.defects)
    @test st.time[] == clock == r.time && d.particle_charge == 0
end
function check(T, shape, cycles, turns, forcing)
    ref = initial()
    st = build(T, (2, 1), shape, cycles, turns, forcing)
    clock = zero(T)
    dir = MPI.bcast(RANK == 0 ? mktempdir() : "", 0, COMM)
    for h in (5 // 8, 1 // 4, 1 // 8)
        fast = T(h) / cycles
        for rep = 1:cycles
            ref = reference(ref, Q(fast))
            clock += fast
        end
        step!(st, st.owners, T(h))
        validate(st, ref, clock)
        @test st.n_sub == cycles && st.last_dt[] == T(h) && st.last_report.dt == fast
        if st.step[] == 1
            save_mpi_checkpoint(dir, st)
            t = st.time[]
            RANK == 1 && (st.time[] = nextfloat(t))
            @test_throws (RANK == 1 ? "clock/history" : "another rank") step!(
                st,
                st.owners,
                T(1 / 8),
            )
            @test !st.busy && st.step[] == 1
            st.time[] = t
            @test step!(st, st.owners, zero(T)) === st
            recovered = build(T, (1, 2), shape, cycles, turns, forcing; empty = true)
            recovered.time[] = T(NaN)
            recovered.last_dt[] = T(Inf)
            recovered.step[] = -1
            load_mpi_checkpoint!(recovered, dir; repartition = true)
            validate(recovered, ref, clock)
            st = recovered
        end
    end
    MPI.Barrier(COMM)
end
@testset "loaded gyromotion" begin
    for T in (Float64, Float32),
        shape in (CIC(), TSC(), PCS()),
        turns in (false, true),
        forcing in (false, true)

        check(T, shape, 2 + turns + 2forcing, turns, forcing)
    end
end
