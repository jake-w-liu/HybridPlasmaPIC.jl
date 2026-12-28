using Random, LinearAlgebra, Test, FFTW, Serialization
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
using HybridPlasmaPIC
include(joinpath(pwd(), "test", "integrators", "support", "ionizing.jl"))
include(joinpath(pwd(), "test", "support", "TestSupport.jl"))
@show VERSION Threads.nthreads() BLAS.get_num_threads()
@assert only(ARGS) in ("original", "fixed")
original = only(ARGS) == "original"
@show original
using .TestSupport
function ckcost(many, tag, directory)
    n = 4096
    g = FourierGrid((256,), (1.0,))
    ps = together(g, spread(n); speed = 0, weight = 1 / 128)
    if many
        ps[1].v[1] .= rand(Xoshiro(43), n) .+ 1
    else
        ps[1].v[1][n] = 1.1
    end
    st, ps = started(g, ps; neutral_inventory = 64, cross_section = 2.0^20, E_iz = 1 / 8)
    step!(st, ps, 1 / 512)
    @assert st.last.events == (many ? n : 1)
    file = joinpath(directory, string(tag, ".", many, ".chk"))
    save_checkpoint(file, st, ps)
    load_checkpoint!(st, ps, file)
    for op in (:save, :restore)
        run() = op == :save ? save_checkpoint(file, st, ps) : load_checkpoint!(st, ps, file)
        run()
        GC.gc()
        samples = [(@timed run()) for j = 1:9]
        @show tag op n many st.last.events !iszero(st.last.field_rounding)
        @show [round(s.time * 1000; digits = 3) for s in samples] sort!([s.time * 1000 for s in samples])[5] minimum(s.bytes for s in samples)
        flush(stdout)
    end
end
mktempdir() do directory
    for b in (false, true)
        ckcost(b, only(ARGS), directory)
    end
end
