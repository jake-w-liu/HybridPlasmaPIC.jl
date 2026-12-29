module Switch
include("book.jl")
end
module LocalLoss
include("local.jl")
end
@show Sys.maxrss()
