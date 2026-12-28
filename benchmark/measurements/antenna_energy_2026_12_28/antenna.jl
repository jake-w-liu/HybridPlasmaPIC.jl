using HybridPlasmaPIC, Serialization, Test
const H = HybridPlasmaPIC
const Q = H._exact_rational
let source = read(joinpath(pwd(), "test/models/antenna_hybrid.jl"), String)
    code =
        "const PATTERN, DX" * first(split(split(source, "const PATTERN, DX")[2], "# A gain that"))
    include_string(@__MODULE__, code)
end
function check_antenna()
    pulse = (times = (0, 1, 2, 3), gains = (1, 0, 0, 1))
    create() =
        driven(; field = 1 / 8, envelope = pulse, reservoir = (energy = 1 // 8, polarity = 1))
    ordinary = create()
    step!(ordinary..., 1)
    step!(ordinary..., 1)
    snapshot = deepcopy(H._checkpoint_state(ordinary...))
    @show pathof(H) VERSION
    @show antenna_work(first(ordinary)).last_envelope_integral
    @assert iszero(antenna_work(first(ordinary)).last)
    step!(ordinary..., 1)
    for credit in (1 // 3, 1 // 4, Q(DX) * Q(nextfloat(0.0))^2 / 4)
        w = snapshot.work
        work = merge(w, (previous = w.previous - credit, total = w.total - credit))
        wrong = merge(snapshot, (; work))
        restored = create()
        mktempdir() do path
            file = joinpath(path, "antenna.chk")
            serialize(file, wrong)
            try
                load_checkpoint!(restored..., file)
            catch e
                @show e
                @assert occursin("magnetic energy grid", sprint(showerror, e))
                return
            end
            @show Float64(credit) Float64(antenna_work(first(restored)).reservoir_energy)
            step!(restored..., 1)
            @show first(ordinary).inner.fields.B[3][1] first(restored).inner.fields.B[3][1]
        end
    end
end
check_antenna()
