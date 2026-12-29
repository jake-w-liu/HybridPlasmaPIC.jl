using HybridPlasmaPIC, LinearAlgebra, FFTW, Test, Serialization
import MPI, PencilArrays, PencilFFTs
@assert VERSION ≥ v"1.13" && !MPI.Initialized()
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
const H = HybridPlasmaPIC
const P = Base.get_extension(H, :HybridPlasmaPICPencilFFTSExt)
println((;
    VERSION,
    blas = BLAS.get_num_threads(),
    threads = Threads.nthreads(),
    root = pathof(H),
    ext = pathof(P),
))
function windows()
    cases = 0
    for shape in (CIC(), TSC(), PCS()),
        n = 1:2:17,
        start = 1:n,
        last = start:n,
        drift in (false, true)

        window = P._pencil_stencil_window((n,), (start:last,), shape, Val(:periodic), drift)
        for i = start:last
            j = only(P._pencil_window_index(window, (i,)))
            @assert j in only(window.inside) && P._pencil_axis_node(only(window.start), n, j) == i
        end
        for i = start-drift:last+drift,
            a in (0.0, prevfloat(0.5), 0.5, nextfloat(0.5), 0.75, prevfloat(1.0))

            s = mod(i - 1 + a, n)
            anchor, weights = H._stencil1d(shape, s)
            for j in eachindex(weights)
                node = mod1(anchor + j, n)
                k = only(P._pencil_window_index(window, (node,)))
                # Ignore a rounded shift to the adjacent anchor.
                actual = mod1(floor(Int, s) + 1, n)
                any(r -> mod1(r, n) == actual, start-drift:last+drift) || continue
                @assert 1 <= k <= only(window.size) &&
                        P._pencil_axis_node(only(window.start), n, k) == node
                cases += 1
            end
        end
    end
    println((; windows = cases))
    return cases
end
function points(T, shape, n)
    g = FourierGrid(n, T.(n))
    p = ParticleSet{3,T}(6)
    for d = 1:3
        p.x[d] .= T.((0, 0.25, 0.5, prevfloat(T(n[d])), T(n[d]) - T(0.625), T(n[d]) - T(0.5)))
    end
    b = P._pencil_stencil_block([p], g, shape, Val(:periodic), map(x -> 1:x, n); anchored = nothing)
    values = [ntuple(k -> T(cos(k + 2 * i[1] - i[2] + 3 * i[3])), 3) for i in CartesianIndices(n)]
    blocks = [values[map(getindex, b.coordinates, Tuple(i))...] for i in CartesianIndices(b.size)]
    stamp = CartesianIndices(ntuple(_ -> H.width(shape), 3))
    dst = ntuple(_ -> zeros(T, 6), 3)
    gather() = P._pencil_gather_population!(
        (dst,),
        (blocks,),
        b,
        p,
        g,
        shape,
        stamp,
        T,
        Val(:periodic),
        Val(:implicit),
        0,
    )
    gather()
    y = ntuple(_ -> zeros(T, 6), 3)
    gather_vector!(y, ntuple(k -> map(v -> v[k], values), 3), p, g, shape)
    @test dst == y
    return @allocated gather()
end
function moments(ps, shape, g, k)
    T = eltype(first(ps).weight)
    sums = [H._DyadicSum() for _ in CartesianIndices(g.n)]
    rows = fill(H._MomentRow(Val(1)), g.n)
    eligible = true
    for p in ps
        eligible &= H._foreach_certified_deposit(p, (k,), g, shape, Val(:periodic)) do node, row
            rows[node...] = H._moment_row_add(rows[node...], row)
        end
        amps(i) = (
            H._dyadic_product(
                H._dyadic_parts(p.q),
                H._dyadic_parts(p.weight[i]),
                H._dyadic_parts(iszero(k) ? one(T) : p.v[k][i]),
            ),
        )
        H._foreach_dyadic_deposit(amps, p, g, shape, Val(:periodic)) do node, terms, _
            H._dyadic_add!(sums[node...], only(terms)...)
        end
    end
    volume = prod(H._exact_rational, g.dx)
    fast =
        eligible &&
        all(row -> last(H._certified_moment(T, row, 1, H._certified_volume(volume))), rows)
    factor = H._PreparedFactor(inv(volume))
    values = map(
        z ->
            H._round_product(T, z.integer, factor, z.power, H._boris_accuracy_mode(), BigInt()),
        sums,
    )
    @test all(
        i -> values[i] == H._from_exact(T, H._exact_rational(sums[i]) / volume),
        eachindex(values),
    )
    return fast, values
end
function overflow(T, shape, n)
    g = FourierGrid((n, n, n), ntuple(_ -> T(n / 2), 3))
    ps = [ParticleSet{3,T}(1; q, m = 1) for q in (1, -1)]
    for p in ps
        p.weight[1] = floatmax(T) * T(0.75)
    end
    @test all(iszero, last(moments(ps, shape, g, 0)))
    for charge in (true, false)
        ps[1].x[1][1] = T(charge)
        ps[1].v[1][1] = charge ? T(1 / 8) : one(T)
        fast, y = moments(charge ? ps : ps[1:1], shape, g, charge ? 0 : 1)
        @test !fast && any(isinf, y)
    end
    st = shape isa CIC ? 1.0 : shape isa TSC ? 3 / 4 : 2 / 3
    mobile = ParticleSet{3,T}(n)
    mobile.x[1] .= T.((collect(0:n-1) .+ 1 / 4) ./ 2)
    eps0 = sqrt(eps(T)) / sqrt(T(n))
    fill!(mobile.weight, floatmax(T) * T(1 / 8) / T(st^2) * (1 - T(3 / 8) * eps0))
    for i = 0:2
        d = i == 0 ? zero(T) : eps0 / (2^(i - 1))
        fill!(mobile.v[1], H._implicit_pic_mean_value(one(T), one(T) + d))
        fast, y = moments([mobile], shape, g, 1)
        @test i == 1 ? !fast && any(isinf, y) : all(isfinite, y)
    end
end
function roundtrips(T, shape)
    g = FourierGrid((5,), (T(5),))
    pop() = [ParticleSet{1,T}(1; q, m = 1) for q in (-1, 1)]
    for fixed in (false, true), turns in (false, true), forcing in (false, true)
        p = pop()
        p[1].x[1][1] = T(0.125)
        p[2].x[1][1] = T(0.75)
        build(p, s) = ImplicitEMPICStepper(
            g,
            s,
            p;
            mobile = [true, !fixed],
            reduce_turns = turns,
            component_forcing = forcing,
            c = 2,
        )
        st = build(p, shape)
        init!(st, p)
        step!(st, p, T(1 / 16))
        path = joinpath(mktempdir(), "state.chk")
        save_checkpoint(path, st, p)
        state = deserialize(path)
        index = shape isa CIC ? 0 : shape isa TSC ? 1 : 2
        @test state.schema == 1 + fixed + 2turns + 4forcing + 8index
        p2 = pop()
        target = build(p2, shape)
        load_checkpoint!(target, p2, path)
        @test target.fields.rho_np1 == st.fields.rho_np1
        @test target.fields.Jraw == st.fields.Jraw
        @test target.fields.E == st.fields.E
        for s in (CIC(), TSC(), PCS())
            s == shape && continue
            p3 = pop()
            other = build(p3, s)
            @test_throws "family/schema/phase" load_checkpoint!(other, p3, path)
            @test !other.initialized[] && !other.busy
        end
    end
end
@testset "A198 noncollective checks" begin
    @test windows() > 200000
    for T in (Float32, Float64), shape in (CIC(), TSC(), PCS())
        println((;
            T,
            shape,
            bytes = [points(T, shape, n) for n in ((1, 1, 1), (3, 3, 3), (3, 5, 7))],
        ))
        for n in (5, 9)
            overflow(T, shape, n)
        end
        roundtrips(T, shape)
        flush(stdout)
    end
    @test !MPI.Initialized()
end
