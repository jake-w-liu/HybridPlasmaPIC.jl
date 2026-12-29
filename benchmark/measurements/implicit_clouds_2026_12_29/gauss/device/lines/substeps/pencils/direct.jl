using HybridPlasmaPIC, Test, MPI, PencilArrays, PencilFFTs, LinearAlgebra, FFTW
@assert VERSION == v"1.13.5" && startswith(pathof(HybridPlasmaPIC), pwd())
@assert Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt) === nothing
BLAS.set_num_threads(1);
FFTW.set_num_threads(1);
ensure_mpi_initialized!()
const COMM = MPI.COMM_WORLD
const RANK = Int(MPI.Comm_rank(COMM))
const RANKS = Int(MPI.Comm_size(COMM))
@assert RANKS == 2
@show ENV["HPIC_CURL_STAGE"]
RANK == 0 && @show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() pkgversion(MPI) RANKS
@assert precision(BigFloat) == 256
function physical(a, g, n)
    v = PencilArrays.global_view(PencilArrays.PencilArray(PencilArrays.pencil(g.physical), a))
    x = zeros(eltype(a), n)
    for I in CartesianIndices(v)
        x[I] = v[I]
    end
    MPI.Allreduce!(x, MPI.SUM, COMM)
    return x
end
function residual(s, n, L, parallel)
    D = length(n)
    field(a) = BigFloat.(parallel ? physical(a, s.g, n) : a)
    init = s.work.old
    final = s.work.endpoint
    E0, B0, E1, B1 = map(u -> map(field, u), (init.E, init.B, final.E, final.B))
    E, B = map((a, b) -> map((x, y) -> (x .+ y) ./ 2, a, b), (E0, B0), (E1, B1))
    coeff = ntuple(d -> big(pi) / (BigFloat(L[d]) * sinpi(big(1) / 3)), D)
    function d(field, I, j)
        j > D && return zero(BigFloat)
        p = CartesianIndex(Base.setindex(Tuple(I), mod1(I[j] + 1, 3), j))
        m = CartesianIndex(Base.setindex(Tuple(I), mod1(I[j] - 1, 3), j))
        coeff[j] * (field[p] - field[m])
    end
    c2 = BigFloat(s.c)^2
    re = rb = zero(BigFloat)
    for I in CartesianIndices(n), a = 1:3
        j, m = mod1(a + 1, 3), mod1(a + 2, 3)
        re = max(re, abs(E1[a][I] - E0[a][I] - c2 * (d(B[m], I, j) - d(B[j], I, m))))
        rb = max(rb, abs(B1[a][I] - B0[a][I] + d(E[m], I, j) - d(E[j], I, m)))
    end
    Float64(max(re, rb))
end
function direct(T, D, parallel, Laxis, Paxis, magnetic)
    n = ntuple(_ -> 3, D)
    L = ntuple(i -> T(3 * (i == Laxis ? 0x1p52 : i == Paxis ? 0x1p-10 : 1.0)), D)
    g = parallel ? distributed_fourier_grid(n, L; process_grid = (RANKS, 1)) : FourierGrid(n, L)
    ps = ParticleSet{D,T}[]
    opts = (; c = T(magnetic ? 1.0 : 0x1p-32), nonlinear_rtol = 0, nonlinear_atol = 64eps(T))
    s =
        parallel ? distributed_implicit_empic(g, ps; opts...) :
        ImplicitEMPICStepper(g, CIC(), ps; opts...)
    tol = Float64(opts.nonlinear_atol)
    bad = 0
    good = 0
    correct = 0
    rejected = 0
    limit = 0
    peak = 0.0
    weakest = Inf
    for pos = 1:2, factor in (-2, -1, 1, 2, 3, 4, 8, 16), line = 1:3
        for f in (s.fields.E..., s.fields.B...)
            fill!(parent(f), zero(T))
        end
        pulse = T(eps(T) * factor / 32)
        target = (magnetic ? s.fields.B : s.fields.E)[6-Laxis-Paxis]
        field = parallel ? PencilArrays.global_view(target) : target
        for I in CartesianIndices(field)
            field[I] = I[Laxis] == line ? one(T) : I[Paxis] == pos ? pulse : zero(T)
        end
        init!(s, ps)
        status = try
            step!(s, ps, T(1))
            :accepted
        catch err
            err isa HybridPlasmaPIC.ImplicitEMConvergenceError || rethrow()
            err.reason
        end
        if status == :accepted || status == :final_residual
            val = residual(s, n, L, parallel)
            if status == :accepted
                good += 1
                peak = max(peak, val / tol)
                if val > tol
                    bad += 1
                    bad <= 2 &&
                        RANK == 0 &&
                        println(
                            "BAD DIRECT ",
                            (;
                                T,
                                D,
                                parallel,
                                Laxis,
                                Paxis,
                                magnetic,
                                pos,
                                factor,
                                line,
                                status,
                                val,
                                tol,
                            ),
                        )
                end
            else
                rejected += 1
                correct += val > tol
                weakest = min(weakest, val / tol)
            end
        else
            limit += 1
        end
    end
    RANK == 0 && println(
        "DIRECT ",
        (;
            T,
            D,
            parallel,
            Laxis,
            Paxis,
            magnetic,
            good,
            bad,
            rejected,
            correct,
            peak,
            weakest,
            limit,
        ),
    )
    flush(stdout)
    return bad + rejected - correct
end
total = 0
for T in (Float64, Float32),
    (D, parallel) in ((3, true), (3, false), (2, false)),
    Laxis = 1:D,
    Paxis = 1:D,
    magnetic in (false, true)

    Laxis == Paxis && continue
    global total += direct(T, D, parallel, Laxis, Paxis, magnetic)
end
@show total Sys.maxrss()
if get(ENV, "HPIC_CURL_STAGE", "") == "candidate"
    @test total == 0
else
    @test get(ENV, "HPIC_CURL_STAGE", "") == "before"
    @test total > 0
end
