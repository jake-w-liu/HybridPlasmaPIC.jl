include("head.jl")
module A214Spectral
include(joinpath(pwd(), "test/device/cuda_implicit_em.jl"))
end
module A214ES
include(joinpath(pwd(), "test/device/cuda_implicit_electrostatic_origin.jl"))
end
module A214Maxwell
include(joinpath(pwd(), "test/device/cuda_spectral_maxwell.jl"))
end
module A214Yee
include(joinpath(pwd(), "test/device/cuda_implicit_yee_em.jl"))
end
module A214FixedCharge
include(joinpath(pwd(), "test/device/cuda_implicit_fixed_charge.jl"))
end
module A214Models
include(joinpath(pwd(), "test/device/cuda_models.jl"))
end
