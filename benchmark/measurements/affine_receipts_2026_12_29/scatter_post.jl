include("primitive.jl")
module Secondary
include("scatter_pre.jl")
end
include(joinpath(pwd(), "test/support/TestSupport.jl"))
module Collisions
using Test
@testset "Neutral and ionizing collisions" begin
    include(joinpath(pwd(), "test/particles/collisions.jl"))
end
end
module CellDrag
using Test
@testset "Electron-ion cell drag" begin
    include(joinpath(pwd(), "test/electrons/electron_ion_cell_drag.jl"))
end
end
module AnnulusWalls
using Test
@testset "Annulus walls" begin
    include(joinpath(pwd(), "test/models/toroidal_annulus_walls.jl"))
end
end
