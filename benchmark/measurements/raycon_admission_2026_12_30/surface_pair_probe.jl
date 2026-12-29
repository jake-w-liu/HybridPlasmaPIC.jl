# Usage from candidate root on Julia 1.13:
# julia --threads=1,0 --check-bounds=yes -O1 --project=... surface_pair_probe.jl <r706records/post>
module A271Pair
using HybridPlasmaPIC, Serialization, Test
data = read(
    joinpath(
        pwd(),
        "benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/dose/inventory/shared/contrast/species/probe.jl",
    ),
    String,
)
include_string(@__MODULE__, first(split(data, "function edit(")))
function same(a, b)
    isequal(a, b) && return true
    typeof(a) === typeof(b) || return false
    if a isa AbstractArray
        return axes(a) == axes(b) && all(i -> same(a[i], b[i]), eachindex(a, b))
    end
    a isa Union{Number,Symbol,Type,AbstractString} && return false
    return nfields(a) > 0 && all(i -> same(getfield(a, i), getfield(b, i)), 1:nfields(a))
end
function run()
    old = joinpath(only(ARGS), "electron")
    before = deserialize(old * ".raw")
    st = anchor(:electron)
    changed = deepcopy(before)
    original = st.rf_heating
    samples = changed.rf_feedback.samples
    n, t = samples[2]
    samples[2] = (n, 65t / 64)
    volumes = H._tah_metric(st.mesh).volumes
    L, R = map(Dict, original.projection)
    nodes = union(keys(L), keys(R))
    S = (Q(st.closure.γ) - 1) * before.last_report.before[3]
    sectors = st.mesh.n[3]
    scale = Q(original.ray.units[1]) * Q(original.ray.temperature)
    a, b = map(pair -> prod(Q, pair) / scale, samples)
    λ = Q(127 // 128)
    hi = maximum(I -> (get(R, I, 0) - get(L, I, 0)) / volumes[I], nodes) * S / sectors
    cap = maximum(I -> (get(R, I, 0) - λ * get(L, I, 0)) / volumes[I], nodes) * S / sectors
    mean = S / (sectors * sum(volumes))
    @show Float64((b - a) / mean) Float64(hi / mean) Float64((b - λ * a) / mean) Float64(cap / mean)
    @test b - a < hi && b - λ * a > 5cap / 4
    @test H._tah_rf_trace_feedback(st.mesh, original, samples) ==
          (before.rf_feedback.density, before.rf_feedback.power)
    fixed = isdefined(H, :_tah_rf_pair_edges!)
    load_checkpoint!(st, old * ".raw")
    step!(st, st.owners, STEP)
    expected = H._checkpoint_state(st)
    mktempdir() do dir
        raw = joinpath(dir, "state")
        arc = joinpath(dir, "archive")
        meta = H.load_run(old * ".arc").meta
        serialize(raw, changed)
        H.save_run(arc, changed, meta)
        for (read, path, ext) in ((load_checkpoint!, raw, ".raw"), (load_archive!, arc, ".arc"))
            restored = anchor(:electron)
            read(restored, old * ext)
            @test same(H._checkpoint_state(restored), before)
            step!(restored, restored.owners, STEP)
            @test same(H._checkpoint_state(restored), expected)
            if fixed
                @test_throws "opening pressure contrast" read(restored, path)
                @test same(H._checkpoint_state(restored), expected)
            else
                read(restored, path)
                @test same(H._checkpoint_state(restored), changed)
            end
            @show read fixed
        end
    end
end
@testset "Pressure and contrast require compatible rings" run()
end
