include(joinpath(@__DIR__, "bench.jl"))
function shadow(st)
    io = IOBuffer()
    for x in XP._implicit_pencil_arrays(st.fields)
        write(io, parent(x))
    end
    for p in st.owners
        for x in (p.x..., p.v..., p.id, p.weight, p.tag)
            write(io, x)
        end
    end
    print(
        io,
        repr(st.last_report),
        repr(st.source_bindings),
        repr(st._population_counts),
        repr(XP._implicit_phase(st)),
    )
    bytes2hex(SHA.sha256(take!(io)))
end
@testset "One overflowing owner rejects exact replay collectively and retries in $T" for T in (
    Float32,
    Float64,
)
    g = distributed_fourier_grid((5, 5, 5), T.((2.5, 2.5, 2.5)); process_grid = (2, 1))
    p = [ParticleSet{3,T}(Int(RANK == 0); q, m = 1) for q in (-1, 1)]
    for s in p
        fill!(s.weight, T(1 / 8))
    end
    st = distributed_implicit_empic(g, p; mobile = [true, false], c = T(2))
    init!(st, p)
    step!(st, p, T(1 / 16))
    prior = shadow(st)
    if RANK == 0
        foreach(x -> fill!(x.weight, floatmax(T)), p)
        p[2].x[1][1] = T(1.0)
    end
    staged = shadow(st)
    msg =
        RANK == 0 ? "complete distributed stencil moment is not finite" :
        "stencil moment assembly and rounding failed on another rank"
    @test_throws msg init!(st, p)
    @test !st.busy
    @test shadow(st) == staged
    if RANK == 0
        foreach(x -> fill!(x.weight, T(1 / 8)), p)
        p[2].x[1][1] = zero(T)
    end
    @test shadow(st) == prior
    @test step!(st, p, zero(T)) === st
    @test shadow(st) == prior
    @test step!(st, p, T(1 / 16)) === st
    @test st.step[] == 2
    @test implicit_em_diagnostics(st).total == 0
end
MPI.Barrier(COMM)
