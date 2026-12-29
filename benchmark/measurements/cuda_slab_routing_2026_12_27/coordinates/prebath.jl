include("base.jl")
using Test, HybridPlasmaPIC
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
include_string(
    Main,
    "function source_slab" * last(
        split(
            first(
                split(
                    read("test/device/cuda_slab_source_kernels.jl", String),
                    "@testset \"Accepted origin",
                ),
            ),
            "function source_slab",
        ),
    ),
)
function checkexposure(shape)
    s = source_slab(shape, false, 1)
    settings = (; frequency = (1.0, 0.0), temperature = 1.0, seed = 7)
    b = K._dcp_bath_configuration(settings, 0.5, s.species)
    cfg = merge(Base.structdiff(s.configuration, NamedTuple{(:pair_supply,)}), (velocity_bath = b,))
    rows = K._dcp_bath_bind(s.species, nothing, b)
    p = K._ces_zero_bath(UInt64(0))
    st = (;
        s...,
        configuration = cfg,
        bath = p,
        bath_rows = rows,
        bath_binding = p,
        pair_supply = nothing,
        pair_rows = nothing,
        accepted_pair = nothing,
    )
    @show shape K._dcp_ready(st)
    changed = (; st..., bath = (; p..., epoch = one(UInt64)))
    @test K._dcp_ready(changed) === nothing
    sent = (;
        st...,
        time = 0.5,
        step = 1,
        last_dt = 0.5,
        bath = (; p..., last_work = 99.0, total_work = 99.0),
    )
    @test K._dcp_ready(sent) === nothing
    before = HybridPlasmaPIC._counter_cell_key(b.seed, K._DCP_BATH_FAMILY, p.epoch)
    after = HybridPlasmaPIC._counter_cell_key(b.seed, K._DCP_BATH_FAMILY, changed.bath.epoch)
    println("CHANGED EPOCH AND WORK ACCEPTED ", shape)
    @assert before != after
    @test_throws "receipt changed" K._ces_bound_bath(changed)
end
foreach(checkexposure, (CIC(), TSC()))
finish()
