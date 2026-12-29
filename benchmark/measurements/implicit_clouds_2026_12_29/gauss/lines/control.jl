using HybridPlasmaPIC, Test, MPI, PencilArrays, PencilFFTs, LinearAlgebra
const H = HybridPlasmaPIC
include(joinpath(pwd(), "test", "support", "pencil_fields.jl"))
const COMM = MPI.COMM_WORLD
@assert startswith(pathof(H), pwd()) && VERSION >= v"1.13.0"
@assert Threads.nthreads() == 1 && LinearAlgebra.BLAS.get_num_threads() == 1
@assert MPI.Comm_size(COMM) == 2
function p(args...)
    RANK == 0 || return
    println(args...)
    flush(stdout)
end
p((VERSION, pathof(H), MPI.Comm_size(COMM), Threads.nthreads(), BLAS.get_num_threads()))
function measure(T, axis, n, family; fixed = false)
    shape = ntuple(d -> d == axis ? n : 3, 3)
    layout = axis == 3 ? (1, 2) : (2, 1)
    grid = distributed_fourier_grid(shape, T.(shape); process_grid = layout)
    ps = ParticleSet{3,T}[]
    s = distributed_implicit_empic(grid, ps)
    init!(s, ps)
    field = s.fields.E[axis]
    fill_cells!(cell -> cell[mod1(axis + 1, 3)] == 0 ? T(4608) : zero(T), field)
    try
        init!(s, ps)
        p((; T, n, axis, init_gauss = implicit_em_diagnostics(s).gauss))
    catch err
        err isa H._ImplicitEMTrialError || rethrow()
        rethrow()
    end
    foreach(a -> fill!(parent(a), zero(T)), s.fields.E)
    init!(s, ps)
    tol = 256eps(T)
    transverse = mod1(axis + 1, 3)
    function check(level0, perturb, sign, node, vary)
        level = T(level0)
        amplitude = nextfloat(level, sign * perturb)
        marker = T(vary)
        expected = abs(BigFloat(amplitude) - BigFloat(level)) * big(pi) / (n * sinpi(1 / big(n)))
        form(cell) = cell[transverse] == 0 ? (cell[axis] == node ? amplitude : level) : marker
        fill_cells!(form, field)
        peak = zero(T)
        if !fixed
            divergence!(s.fields.Jraw[1], s.fields.E, grid)
            peak = MPI.Allreduce(maximum(abs, parent(s.fields.Jraw[1])), max, COMM)
            fill!(parent(s.fields.Jraw[1]), zero(T))
            if perturb != 0 && peak > tol || perturb == 0 && peak <= tol
                return false
            end
        end
        gauss = try
            implicit_em_diagnostics(s).gauss
        catch e
            e isa H._ImplicitEMTrialError || rethrow()
            Inf
        end
        p((;
            T,
            axis,
            n,
            level,
            perturb,
            sign,
            node,
            marker,
            gauss,
            peak,
            tol,
            ratio = Float64(expected / tol),
            admitted = isfinite(gauss),
        ))
        if fixed
            if iszero(perturb)
                @test iszero(gauss)
            else
                @test isfinite(gauss) == (expected <= tol)
                isfinite(gauss) && @test gauss ≈ Float64(expected) rtol = 64eps(T)
            end
        end
        true
    end
    if !fixed
        for marker in (0, 1, -64, 128), level in (4608, 1 << 16)
            check(level, 0, 1, 0, marker) && break
        end
        for marker in (0, -64, 128), level = 65:127, sign in (-1, 1), node in (0, n - 1)
            check(level, 5, sign, node, marker) && break
        end
    else
        for marker in (0, -64, 128),
            level in (68, 83, 91, 94, 96, 111, 113),
            sign in (-1, 1),
            node in (0, n - 1),
            perturb in (0, 3, 5)

            check(level, perturb, sign, node, marker)
        end
    end
    p((; T, axis, n, peak_memory = Sys.maxrss()))
end
for T in (Float32, Float64), n in (7, 11), axis in (2, 3, 1)
    measure(T, axis, n, :transverse; fixed = !isempty(ARGS))
end

include("cost.jl")
