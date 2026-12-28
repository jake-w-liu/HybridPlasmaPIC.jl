using HybridPlasmaPIC, LinearAlgebra, Random
const HP = HybridPlasmaPIC
const L = (80.0, 16.0)
const GUIDE = (cosd(65.0), sind(65.0), 0.0)
const U = -3.3
const N = 1.01
function build(h)
    nx, ny = Int.(L ./ h)
    op = MixedShockOperators((nx + 1, ny), L)
    ions = ParticleSet{2,Float64}(nx * ny; q = 1.0, m = 1.0)
    for (p, (i, j)) in enumerate(Iterators.product(1:nx, 1:ny))
        ions.x[1][p], ions.x[2][p] = (i - 0.5) * h, (j - 0.5) * h
        ions.v[1][p] = U
    end
    weight = N * h * h
    ions.weight .= weight
    assign_global_particle_ids!(ions)
    src = (OpenHallReservoir(1.0, -1.0, 0.0), OpenHallReservoir(N, -U, 0.5; weight))
    st = OpenHallHybrid(
        op,
        HybridModel(PolytropicElectrons(0.25, 1.0, 5 / 3)),
        [ions],
        [src];
        rng = Xoshiro(1),
        ion_boundary = (:specular, :absorbing),
        targets = (GUIDE[2:3], GUIDE[2:3]),
        normal_field = GUIDE[1],
        B = map(g -> fill(g, op.n), GUIDE),
        field_rtol = 1e-6,
        max_levels = 12,
        max_births = 10000,
        max_particles = 100000,
        max_draws = 1000000,
    )
    init!(st, [ions])
    @assert all(==(N), st.fields.n)
    @assert all(u -> isapprox(u, U; rtol = 2eps()), st.fields.ui[1])
    @assert st.sat_speeds == (0.0, 3.3)
    return st
end
function check(st, h, k, lambda)
    nx, ny = st.op.n
    y = st.op.coordinates[2]
    data = readlines(joinpath(only(ARGS), "b_$(h)_$(k).txt"))
    u = reshape([complex(parse.(Float64, split(x))...) for x in data], nx, 3)
    @assert max(abs(u[1, 1]), abs(u[nx, 1]), abs(u[nx, 3])) < 1e-13
    u[1, 1] = u[nx, 1] = u[nx, 3] = 0
    expected = ntuple(c -> u[:, c] * transpose(cispi.(k .* y)), 3)
    # Distinguish the linear contribution using four rate evaluations per amplitude.
    # w has nonzero face support as in packet.jl. By symmetry this eliminates all
    # terms quadratic in v,w, without any disjoint-support assumption.
    w = ntuple(c -> zeros(nx, ny), 3)
    w[1][end-1, :] .= h * pi * k .* cospi.(k .* y)
    w[2][end-2, :] .= -sinpi.(k .* y) ./ 2
    w[2][end, :] .= sinpi.(k .* y)
    function rate(s, t)
        B = ntuple(c -> GUIDE[c] .+ s .* real.(expected[c]) .+ t .* w[c], 3)
        out = map(similar, B)
        HP._open_hall_rate!(
            st,
            out,
            B,
            st.fields.n,
            st.fields.ui,
            nothing,
            nothing,
            nothing,
            nothing,
        )
        out
    end
    for amp in (0.0625, 0.125)
        plus, minus = rate(amp, amp), rate(-amp, -amp)
        up, down = rate(0.0, amp), rate(0.0, -amp)
        projected = ntuple(c -> (plus[c] .- minus[c] .- up[c] .+ down[c]) ./ (2amp), 3)
        predicted = map(w -> real.(lambda .* w), expected)
        err = sqrt(
            sum(c -> sum(abs2, projected[c] .- predicted[c]), 1:3) /
            sum(a -> sum(abs2, a), predicted),
        )
        growth =
            sum(c -> sum(st.op.sbp.H .* projected[c] .* real.(expected[c])), 1:3) /
            sum(c -> sum(st.op.sbp.H .* real.(expected[c]) .^ 2), 1:3)
        println((; h, k, amp, growth, lambda, err))
        @assert err < 1e-10
    end
end
@assert VERSION == v"1.13.5"
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
for (h, waves) in (
    (
        0.5,
        (0.07817636036069713 - 0.9400150636135032im, 3.2602297793743815e-7 - 6.9979307560363875im),
    ),
    (0.25, (0.0990574902238524 - 2.2884494776760995im, 0.4582928433955663 - 7.321788416179832im)),
)
    st = build(h)
    for (k, lambda) in zip((0.5, 1.0), waves)
        check(st, h, k, lambda)
    end
end
