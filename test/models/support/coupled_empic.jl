# Small plasmas for the electromagnetic collections that choose their intervals by an error
# estimate. The files that test them include this fixture.
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

const TOLERANCE = (x = 1 / 2, v = 1 / 2, E = 1 / 2, B = 1 / 2, clock = 1e-13)
const CONTROL = (
    pair = :projected_euler_heun_v1,
    metric = :component_max_v1,
    domain = :cic_tsc_continuous_v1,
    atol = TOLERANCE,
    rtol = map(zero, TOLERANCE),
    h_min = 1 / 1024,
    h_max = 1 / 4,
    max_trials = 1000,
    max_force_evals = 10_000,
    max_deposits = 100_000,
    max_fft_calls = 100_000,
    max_report_cells = 1_000_000,
)
control(; options...) = (; CONTROL..., options...)
allowed(; options...) = (; TOLERANCE..., options...)

# Two mobile populations, a fixed one that balances their charge, and an empty one. The second
# particle is about to leave through the upper end of the box.
function plasma(L, T = Float64; planar = length(L) == 1, fast = -3 / 8)
    third = planar ? 0 : 0.125
    rows = (
        (-2, 3, 3 / 8, [0.3 0.1; 0.995 0.7], [0.25 -0.5 third; 0.625 0.375 -third]),
        (1, 5, 1 / 2, [0.55 0.35], [fast 0.125 third]),
        (1, 1, 1, [0.8 0.6], [0 0 0]),
        (3, 7, 1, zeros(0, 2), zeros(0, 3)),
    )
    return map([rows...]) do (q, m, weight, x, v)
        ps = ParticleSet{length(L),T}(size(x, 1); q, m)
        foreach(d -> ps.x[d] .= L[d] .* x[:, d], eachindex(L))
        foreach(c -> ps.v[c] .= v[:, c], 1:3)
        ps.weight .= weight
        return ps
    end
end
const MOBILE = [true, true, false, true]

# The components of the fields as columns with a row for each cell. The planar model has three.
columns(f, a, b) = Float64.(hasproperty(f, a) ? stack(vec, getproperty(f, a)) : b(zero(f.Ex)))
electric(f) = columns(f, :E, none -> [f.Ex f.Ey none])
magnetic(f) = columns(f, :B, none -> [none none f.Bz])
current(f) = columns(f, :J, none -> [f.Jx f.Jy none])
function set_fields!(es, E, B)
    planar = es isa EMPIC1D
    foreach((a, c) -> vec(a) .= E[:, c], planar ? (es.Ex, es.Ey) : es.E, 1:3)
    foreach((a, c) -> vec(a) .= B[:, c], planar ? (es.Bz,) : es.B, planar ? (3:3) : (1:3))
    return es
end

# A particle with charge and mass one but without weight feels the uniform fields Ex and Bz and
# leaves them as they are.
function marker(; Ex = 0, Bz = 0, v = (1 / 8, 0, 0), start = true, options...)
    ps = ParticleSet{1,Float64}(1; q = 1, m = 1)
    ps.x[1][1], ps.weight[1] = 5 / 4, 0
    foreach((a, value) -> a[1] = value, ps.v, v)
    defaults = (c = 1, species_dt = [1], event_budget = 64, error_control = CONTROL)
    es = EMPIC1D(FourierGrid((8,), (4.0,)), [ps]; defaults..., options...)
    fill!(es.Ex, Ex)
    fill!(es.Bz, Bz)
    start && init_empic!(es, [ps])
    return es, [ps]
end
