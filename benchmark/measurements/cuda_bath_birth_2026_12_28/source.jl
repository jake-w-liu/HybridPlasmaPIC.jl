using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() ||
    error("A physical NVIDIA device and cuFFT are required")
CUDA.allowscalar(false)
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
include(joinpath(pkgdir(HybridPlasmaPIC), "benchmark/support/cuda_calls.jl"))
snapshot(st) = cuda_electrostatic_host_snapshot(st)
const DT = 1 / 8
const DRIFT = (1 / 4, -1 / 2, 1 / 8)
const WARM = (; frequency = (2, 3), temperature = 1 / 4, seed = 557)
const COLD = (; frequency = (2, 2), temperature = 0, seed = 557)
function make(
    n::NTuple{D},
    T,
    kind;
    counts = (0, 0),
    bath = WARM,
    rate = 40,
    cap = 12,
    weight = 1 / 256,
    dt = DT,
    order = :bath_then_birth,
) where {D}
    data = map(1:2) do i
        p = ParticleSet{D,T}(counts[i]; q = (2i - 3) / 8, m = i)
        for j in eachindex(p.weight)
            p.weight[j] = T(weight)
            p.id[j] = UInt64(2j + i)
            for d = 1:D
                p.x[d][j] = (2i + j + d) / 8
            end
        end
        device(p)
    end
    law = if kind === :pairs
        (; pair_supply = (; rate, capacity = cap, weight, velocity = DRIFT, seed = 121, tag = 1))
    elseif kind === :photo
        (;
            photoionization = (;
                capacity = cap,
                weight,
                hazard = 4,
                seed = 981,
                photon_energy = 2,
                binding_energy = 1,
                tag = 2,
            )
        )
    else
        error("unknown source")
    end
    return init!(
        cuda_electrostatic_stepper(
            n,
            T.(n),
            data;
            dt,
            shape = CIC(),
            velocity_bath = bath,
            source_order = order,
            law...,
        ),
    )
end
