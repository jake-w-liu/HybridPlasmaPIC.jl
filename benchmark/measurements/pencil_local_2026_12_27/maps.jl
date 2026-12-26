# Hold the physical pencil fixed and vary only the global y extent.
# A synthetic layout isolates the index storage without allocating a grid.
using HybridPlasmaPIC, MPI, PencilArrays, PencilFFTs
const EXT = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
const LOCAL = isdefined(EXT, :_pencil_stencil_window)

function construct(extent)
    grid = (n = (16, extent, 16),)
    box = (1:16, (extent-15):extent, 1:16)
    # On the anchored path only the presence of a population matters.
    particles = ((weight = (1.0,),),)
    boundary = Val(:fold_x)
    if LOCAL
        return EXT._pencil_stencil_block(particles, grid, PCS(), boundary, box; anchored = box)
    end
    return EXT._pencil_stencil_block(particles, grid, PCS(), boundary, Val(3); owned = box)
end

function sample(extent)
    block = construct(extent)
    @assert block.size == (16, 19, 16)
    @assert Set(block.coordinates[2]) == Set(mod1.(extent-16:extent+2, extent))
    for j in block.coordinates[2]
        i = EXT._pencil_block_index(block, (1, j, 1))
        @assert block.coordinates[2][i[2]] == j
    end
    scratch = Base.summarysize(block)
    GC.gc()
    costs = map(1:7) do _
        t = @timed construct(extent)
        (t.time * 1.0e6, t.bytes)
    end
    println((extent = extent, slots = length(block.slots[2]), scratch = scratch, costs = costs))
end

println((VERSION, Threads.nthreads(), pathof(HybridPlasmaPIC), LOCAL))
for extent in (256, 4096, 65536, 1048576)
    sample(extent)
end
