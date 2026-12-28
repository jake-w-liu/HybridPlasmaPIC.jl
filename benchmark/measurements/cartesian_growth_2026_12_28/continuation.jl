using HybridPlasmaPIC, Test, Serialization
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA device required")
CUDA.allowscalar(false)
function device(ps::ParticleSet{D,T}) where {D,T}
    f(x) = CUDA.CuArray{eltype(x),1,CUDA.DeviceMemory}(x)
    return ParticleSet{D,T}(
        map(f, ps.x),
        map(f, ps.v),
        f(ps.weight),
        f(ps.id),
        f(ps.tag),
        ps.q,
        ps.m,
    )
end
println((; VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device())))
function build(n::NTuple{D}, T, shape, charge_sum, key; empty = false) where {D}
    species = map(1:2) do s
        row = ParticleSet{D,T}(empty ? 0 : 1; q = (2s - 3) / 8, m = s)
        if !empty
            row.id[1] = s
            for d = 1:D
                row.x[d][1] = T(0.5)
                row.v[d][1] = T(s / 5)
            end
        end
        device(row)
    end
    cfg = (; seed = 3, capacity = 80, weight = 1 / 16)
    choice =
        key == :pair ? (; pair_supply = (; cfg..., rate = 50.0, velocity = (0, 0, 0.125))) :
        (; photoionization = (; cfg..., hazard = 3, photon_energy = 2.0, binding_energy = 1.0))
    init!(cuda_electrostatic_stepper(n, map(T, n), species; dt = 0.1, shape, charge_sum, choice...))
end
function check(n, T, shape, charge, key)
    fresh(empty = false) = build(n, T, shape, charge, key; empty)
    snap = cuda_electrostatic_host_snapshot
    st = fresh()
    @show n T key snap(st).schema
    for i = 1:3
        step!(st)
        @show st.pair_supply
        @assert st.pair_supply.born > 0
    end
    @show cuda_electrostatic_host_diagnostics(st).step
    mktempdir() do d
        f = joinpath(d, "tmp")
        save_checkpoint(f, st)
        archive_run(f * ".a", st; rng_seed = 3)
        s = snap(st)
        nxt = snap(step!(st))
        for (read!, file) in ((load_checkpoint!, f), (load_archive!, f * ".a"))
            r = fresh(true)
            read!(r, file)
            @test isequal(snap(r), s)
            @test isequal(snap(step!(r)), nxt)
        end
    end
end
@testset "growth" begin
    for key in (:pair, :photo)
        check((4, 4), Float32, CIC(), :signed_bins, key)
        check((4, 4, 4), Float64, PCS(), nothing, key)
    end
end
