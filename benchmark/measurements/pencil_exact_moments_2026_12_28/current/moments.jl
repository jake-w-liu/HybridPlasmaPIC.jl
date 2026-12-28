using HybridPlasmaPIC, Test, Random
import MPI, PencilArrays, PencilFFTs
ensure_mpi_initialized!()
const COMM = MPI.COMM_WORLD
const P = Int(MPI.Comm_size(COMM))
const R = Int(MPI.Comm_rank(COMM))
const H = HybridPlasmaPIC
const E = Base.get_extension(H, :HybridPlasmaPICPencilFFTSExt)
const Q = Rational{BigInt}
const emit = x -> R == 0 ? (println(x); flush(stdout)) : nothing
function weights(::CIC, s::T) where {T}
    a = floor(Int, s)
    r = s - a
    return a, (one(T) - r, r)
end
function weights(::TSC, s::T) where {T}
    a = round(Int, s)
    r = s - a
    h = T(0.5)
    return a - 1, (h * (h - r)^2, T(0.75) - r^2, h * (h + r)^2)
end
function weights(::PCS, s::T) where {T}
    a = floor(Int, s)
    f = s - a
    r = one(T) - f
    B(x) = (T(4) - x^2 * (T(6) - T(3) * x)) / T(6)
    return a - 1, (r^3 / T(6), B(f), B(r), f^3 / T(6))
end
function term!(sums, shape, g, q, w, x, v)
    st = ntuple(d -> weights(shape, mod(x[d], g.L[d]) / g.dx[d]), 3)
    for I in CartesianIndices(map(z -> length(last(z)), st))
        ijk = ntuple(d -> mod1(st[d][1] + I[d], g.n[d]), 3)
        f = Q(q) * Q(w) * prod(d -> Q(st[d][2][I[d]]), 1:3)
        if !iszero(f)
            sums[1][ijk...] += f
            for c = 1:3
                sums[c+1][ijk...] += f * Q(v[c])
            end
        end
    end
end
function verify(g, shape, style)
    T = eltype(g.L)
    sums = ntuple(_ -> fill(Q(0), g.n), 4)
    factors = (nextfloat(T(1.375)), -nextfloat(T(1.375)), prevfloat(T(0.625)))
    bg = style == 1 ? T.((0.1875, 0, -0.875, 0)) : ntuple(_ -> zero(T), 4)
    rng = Xoshiro(0x89ea723)
    n = 31
    rows = [Tuple{T,NTuple{3,T},NTuple{3,T}}[] for _ in factors]
    receive(s, i) = style == 3 ? 0 : mod(i + s, P)
    for i = 1:n
        x = map(L -> rand(rng, T) * L, g.L)
        i == 1 && (x = map(prevfloat, g.L))
        i == 2 && (x = map(zero, g.L))
        i == 3 && (x = map(L -> nextfloat(zero(L)), g.L))
        w = style == 2 ? floatmax(T) : rand(rng, T)
        v = ntuple(_ -> T(2) * randn(rng, T), 3)
        for s in eachindex(factors)
            ww = s <= 2 ? w : rand(rng, T)
            vv = s <= 2 ? v : ntuple(_ -> T(0.8) * randn(rng, T), 3)
            style == 4 && (ww *= T(prod(Q, g.dx)))
            s == 3 && i == 1 && (ww = nextfloat(zero(T)))
            term!(sums, shape, g, factors[s], ww, x, vv)
            R == receive(s, i) && push!(rows[s], (ww, x, vv))
        end
    end
    ps = map(enumerate(rows)) do (s, items)
        a = ParticleSet{3,T}(length(items); q = factors[s], m = 1)
        for (i, (w, x, v)) in enumerate(items)
            a.weight[i] = w
            for d = 1:3
                a.x[d][i] = x[d]
                a.v[d][i] = v[d]
            end
        end
        a
    end
    out = ntuple(_ -> distributed_field(g), 4)
    layout = E._pencil_particle_layout(g)
    V = prod(Q, g.dx)
    reference = setprecision(BigFloat, 6144) do
        map((sum, b) -> map(v -> T(BigFloat(Q(b) + v / V)), sum), sums, bg)
    end
    function compare(components, midpoints = nothing)
        dest = map(c -> out[1+c], components)
        b = map(c -> bg[1+c], components)
        E._pencil_deposit_moments!(
            dest,
            ps,
            g,
            layout,
            b,
            components,
            shape,
            "independent moments";
            midpoints,
        )
        mismatches = 0
        for c in components
            a = PencilArrays.global_view(out[1+c])
            ref = reference[1+c]
            for I in CartesianIndices(a)
                if !isequal(a[I], ref[I])
                    mismatches += 1
                    mismatches <= 2 && @show shape T c I a[I] ref[I]
                end
            end
        end
        @test MPI.Allreduce(mismatches, +, COMM) == 0
    end
    compare((0, 1, 2, 3))
    foreach(s -> foreach(reverse!, (s.x..., s.v..., s.weight)), ps)
    reverse!(ps)
    compare((0,))
    mid = map(a -> deepcopy(a.x), ps)
    for s in ps, v in s.x
        fill!(v, T(0.375))
    end
    original = map(a -> deepcopy(a.x), ps)
    compare((1, 2, 3), mid)
    @test original == map(a -> a.x, ps)
    return nothing
end
function check(T)
    n = (7, max(5, P | 1), max(5, P | 1))
    for layout in unique(((P, 1), (1, P)))
        g = distributed_fourier_grid(n, n .* T.((0.3, 0.78125, 2.15625)); process_grid = layout)
        for sh in (CIC(), TSC(), PCS()), style = 1:3
            verify(g, sh, style)
        end
    end
    k = T === Float32 ? -35 : -115
    g = distributed_fourier_grid(n, map(x -> ldexp(T(x), k), n); process_grid = (P, 1))
    verify(g, CIC(), 4)
    verify(g, PCS(), 4)
end
function bench(mode, N, n)
    T = Float64
    g = distributed_fourier_grid(n, T.(n); process_grid = (P, 1))
    layout = E._pencil_particle_layout(g)
    owned = layout.by_rank[layout.rank]
    rng = Xoshiro(0x37563 + R)
    out = ntuple(_ -> distributed_field(g), 4)
    rows = mode == :sparse ? (R == 0 ? 2 : 0) : N
    a = ParticleSet{3,T}(rows; q = 1, m = 1)
    b = ParticleSet{3,T}(rows; q = -1, m = 1)
    for i = 1:rows
        for d = 1:3
            x = rand(rng, owned[d]) - 1 + rand(rng)
            a.x[d][i] = b.x[d][i] = x
            a.v[d][i] = b.v[d][i] = randn(rng)
        end
        a.weight[i] = b.weight[i] = rand(rng)
    end
    if mode in (:sparse, :full) && R == 0
        b.weight[1] = 2.0^-170
    elseif mode == :selective && R == 0
        b.x[1][1] = mod(a.x[1][1] + 1, n[1])
    end
    species =
        mode == :fast ? [a] : mode == :selective ? [a, H._subset_particles(b, Int[2])] : [a, b]
    ff() = E._pencil_deposit_moments!(
        out,
        species,
        g,
        layout,
        (0.0, 0.0, 0.0, 0.0),
        (0, 1, 2, 3),
        CIC(),
        "benchmark",
    )
    ff()
    ff()
    tm = Float64[]
    mem = Int[]
    for i = 1:5
        MPI.Barrier(COMM)
        info = @timed ff()
        push!(tm, MPI.Allreduce(info.time, max, COMM))
        push!(mem, MPI.Allreduce(info.bytes, max, COMM))
    end
    emit("$P $mode $N $n sec=$(sort(tm)[3]) bytes=$(sort(mem)[3])")
end
if "check" in ARGS
    @testset "independent replay $T" for T in (Float64, Float32)
        check(T)
    end
end
if "bench" in ARGS
    for s in (:sparse, :fast, :selective, :full, :cancel)
        bench(s, 8192, (33, 33, 33))
    end
    bench(:sparse, 1, (65, 65, 65))
end
