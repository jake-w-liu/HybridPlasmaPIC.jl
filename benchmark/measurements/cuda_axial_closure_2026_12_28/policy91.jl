include("helpers91.jl")
ions = ions91(4; weights = [1.0, 2.0, 1.0, 1.0])
st = init!(build91(CGLElectrons{Float64}(0x1p60, 1.0), 4; shape = TSC(), p = ions))
save_checkpoint("before-axis91.chk", st)
