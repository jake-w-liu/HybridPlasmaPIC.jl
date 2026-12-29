include("base.jl")
module SlabSources
include(joinpath(pwd(), "test", "device", "cuda_slab_source_kernels.jl"))
end
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
function optical(shape)
    st = SlabSources.source_slab(shape, true, 1)
    cfg = st.configuration.photoionization
    @test K._dcp_ready(st) === nothing
    records = Array(st.photo_stock.lifetimes)
    before = K._ces_photo_counts(st, st.photo_stock, cfg, 0.0, 0.5)
    i = findfirst(r -> r[1] > 0.5, records)
    initially = records[i]
    try
        records[i] = (0.5, initially[2])
        @assert issorted(records)
        copyto!(st.photo_stock.lifetimes, records)
        @show shape before initially
        @show K._dcp_ready(st)
        @show K._ces_photo_counts(st, st.photo_stock, cfg, 0.0, 0.5)
        @test_throws "native neutral optical" K._dcp_photo_native_stock(st)
    finally
        records[i] = initially
        copyto!(st.photo_stock.lifetimes, records)
    end
    @test K._dcp_ready(st) === nothing
    @test K._dcp_photo_native_stock(st) === nothing
end
foreach(optical, (CIC(), TSC()))

finish()
