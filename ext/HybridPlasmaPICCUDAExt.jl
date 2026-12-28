module HybridPlasmaPICCUDAExt

import CUDA
import HybridPlasmaPIC

HybridPlasmaPIC.extension_dependency_module(::Val{:cuda}) = CUDA
HybridPlasmaPIC.extension_device_array_type(::Val{:cuda}) = CUDA.CuArray

function HybridPlasmaPIC._convert_normalization(
    value::CUDA.AnyCuArray,
    kind::Symbol,
    u::HybridPlasmaPIC.PlasmaUnits,
    inverse,
)
    return HybridPlasmaPIC._convert_normalization_device(value, kind, u, inverse)
end

_cuda_functional() =
    try
        CUDA.functional()
    catch err
        false
    end

function _cuda_optional_bytes(f)
    try
        return f()
    catch err
        return nothing
    end
end

function HybridPlasmaPIC.backend_memory_status(::Val{:cuda})
    functional = _cuda_functional()
    if !functional
        return HybridPlasmaPIC.BackendMemoryStatus(
            :cuda,
            false,
            isdefined(CUDA, :pool_status) || isdefined(CUDA, :reclaim);
            note = "CUDA package is loaded, but no functional CUDA device is available",
        )
    end

    free = _cuda_optional_bytes(CUDA.free_memory)
    total = _cuda_optional_bytes(CUDA.total_memory)
    used = isdefined(CUDA, :used_memory) ? _cuda_optional_bytes(CUDA.used_memory) : nothing
    cached = isdefined(CUDA, :cached_memory) ? _cuda_optional_bytes(CUDA.cached_memory) : nothing
    reserved = used === nothing || cached === nothing ? nothing : used + cached
    return HybridPlasmaPIC.BackendMemoryStatus(
        :cuda,
        true,
        isdefined(CUDA, :pool_status) || isdefined(CUDA, :reclaim);
        total_bytes = total,
        free_bytes = free,
        used_bytes = used,
        cached_bytes = cached,
        reserved_bytes = reserved,
        note = "CUDA memory telemetry",
    )
end

function HybridPlasmaPIC.reclaim_backend_memory!(::Val{:cuda})
    functional = _cuda_functional()
    functional || return false
    if isdefined(CUDA, :reclaim)
        CUDA.reclaim()
        return true
    end
    return false
end

function HybridPlasmaPIC.disallow_scalar_indexing!(::Val{:cuda})
    CUDA.allowscalar(false)
    return nothing
end

include("cuda_hybrid/types.jl")
include("cuda_hybrid/validation.jl")
include("cuda_hybrid/kernels.jl")
include("cuda_hybrid/motion_accuracy.jl")
include("cuda_hybrid/thermal.jl")
include("cuda_hybrid/cgl.jl")
include("cuda_hybrid/fourier.jl")
include("cuda_hybrid/evolution.jl")
include("cuda_hybrid/snapshot.jl")
include("cuda_hybrid/checkpoint.jl")
include("cuda_hybrid/thermal_checkpoint.jl")
include("cuda_hybrid/cgl_checkpoint.jl")
include("cuda_hybrid/cartesian_kernels.jl")
include("cuda_hybrid/cartesian_diffusion.jl")
include("cuda_hybrid/cartesian_heat.jl")
include("cuda_hybrid/cartesian_pressure.jl")
include("cuda_hybrid/cartesian.jl")
include("cuda_hybrid/cartesian_cgl.jl")
include("cuda_hybrid/cartesian_checkpoint.jl")
include("cuda_coupling.jl")
include("cuda_motion.jl")
include("cuda_axial_open_hall/types.jl")
include("cuda_axial_open_hall/kernels.jl")
include("cuda_axial_open_hall/guide_field.jl")
include("cuda_axial_open_hall/reservoirs.jl")
include("cuda_axial_open_hall/outflow.jl")
include("cuda_axial_open_hall/evolution.jl")
include("cuda_axial_open_hall/checkpoint.jl")
include("cuda_axial_open_hall/outflow_checkpoint.jl")
include("cuda_camcl/evolution.jl")
include("cuda_camcl/cartesian.jl")
include("cuda_camcl/checkpoint.jl")
include("cuda_camcl/cartesian_checkpoint.jl")
include("cuda_electrostatic/kernels.jl")
include("cuda_electrostatic/velocity_bath.jl")
include("cuda_electrostatic/coulomb.jl")
include("cuda_electrostatic/evolution.jl")
include("cuda_electrostatic/checkpoint.jl")
include("cuda_electrostatic/relativistic_evolution.jl")
include("cuda_electrostatic/relativistic_checkpoint.jl")
include("cuda_electrostatic/cartesian_kernels.jl")
include("cuda_electrostatic/cartesian_bath.jl")
include("cuda_electrostatic/cartesian.jl")
include("cuda_electrostatic/cartesian_checkpoint.jl")
include("cuda_yee_em/kernels.jl")
include("cuda_yee_em/evolution.jl")
include("cuda_yee_em/checkpoint.jl")
include("cuda_toroidal_solid/evolution.jl")
include("cuda_toroidal_solid/checkpoint.jl")
include("cuda_toroidal_solid/diagnostics.jl")
include("cuda_yee_em/pec_particles.jl")
include("cuda_yee_em/pec_particles_checkpoint.jl")
include("cuda_implicit_electrostatic/kernels.jl")
include("cuda_implicit_electrostatic/evolution.jl")
include("cuda_implicit_electrostatic/checkpoint.jl")
include("cuda_implicit_yee_em/evolution.jl")
include("cuda_implicit_em/maxwell.jl")
include("cuda_implicit_em/particles.jl")
include("cuda_implicit_em/evolution.jl")
include("cuda_implicit_em/checkpoint.jl")
include("cuda_adaptive_maxwell/plan.jl")
include("cuda_adaptive_maxwell/kernels.jl")
include("cuda_adaptive_maxwell/evolution.jl")
include("cuda_adaptive_maxwell/checkpoint.jl")
include("cuda_slab_gyrokinetic/kernels.jl")
include("cuda_slab_gyrokinetic/evolution.jl")
include("cuda_slab_gyrokinetic/checkpoint.jl")
include("cuda_mpi_electrostatic/kernels.jl")
include("cuda_mpi_electrostatic/evolution.jl")
include("cuda_mpi_electrostatic/checkpoint.jl")

end # module
