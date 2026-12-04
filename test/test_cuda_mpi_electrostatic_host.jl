# Run in a fresh process with CUDA loaded. No device, MPI rank or communicator
# is used: only the pure host layout planner and ownership helpers run here.
module CUDAMPIElectrostaticHostTests
using Test
using HybridPlasmaPIC
import CUDA
import Random

# Independent oracle: recompute every prefix from scratch for each candidate cut.
function oracle_layout(counts, P, w)
    n = length(counts)
    T = sum(Int128, counts; init = Int128(0))
    iszero(T) && return ([(r + 1) * n ÷ P for r = 0:(P-1)], false)
    cuts = Int[]
    previous = 0
    clamped = false
    for k = 1:(P-1)
        c = findfirst(j -> Int128(P) * sum(Int128, counts[1:j]; init = Int128(0)) >= k * T, 1:n)
        cut = min(max(c, previous + w), n - (P - k) * w)
        clamped |= cut != c
        push!(cuts, cut)
        previous = cut
    end
    push!(cuts, n)
    return cuts, clamped
end

oracle_owner(layout, cell) = count(<(cell), layout)

function oracle_loads(counts, layout)
    lower = 1
    return map(layout) do upper
        load = sum(counts[lower:upper])
        lower = upper + 1
        load
    end
end

@testset "MPI/CUDA slab electrostatic host layout planner" begin
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
    @test ext !== nothing
    resident = ext._ResidentCUDAMPIES{Nothing}
    @test isconcretetype(resident) && resident <: CUDAMPIElectrostaticStepper
    @test :cuda_mpi_electrostatic_rebalance! in names(HybridPlasmaPIC)
    rebalance = HybridPlasmaPIC.cuda_mpi_electrostatic_rebalance!
    @test which(rebalance, Tuple{resident}).module === ext
    @test hasmethod(save_mpi_checkpoint, Tuple{String,resident})
    @test hasmethod(load_mpi_checkpoint!, Tuple{resident,String})

    # Hand-derived cuts: T = 12, P = 2 places the cut at the first cell
    # whose prefix reaches 6, then the TSC width clamp moves a spike cut.
    @test ext._dcp_balanced_layout(Int64[0, 0, 10, 0, 0, 0, 0, 2], 2, 1) == [3, 8]
    @test ext._dcp_balanced_layout(Int64[10, 0, 0, 0, 0, 0, 0, 2], 2, 1) == [1, 8]
    @test ext._dcp_balanced_layout(Int64[10, 0, 0, 0, 0, 0, 0, 2], 2, 2) == [2, 8]
    @test ext._dcp_balanced_layout(Int64[0, 0, 0, 0, 0, 0, 0, 12], 2, 2) == [6, 8]
    @test ext._dcp_balanced_layout(zeros(Int64, 7), 3, 2) == [2, 4, 7]
    @test ext._dcp_balanced_layout(ones(Int64, 9), 3, 1) == [3, 6, 9]
    @test_throws ArgumentError ext._dcp_balanced_layout(ones(Int64, 5), 3, 2)
    @test_throws ArgumentError ext._dcp_balanced_layout(Int64[1, -1, 2, 0], 2, 1)
    @test_throws OverflowError ext._dcp_balanced_layout(fill(typemax(Int64), 4), 2, 1)

    # No-regression rule: from the uniform layout [1, 3], counts [2, 3, 1]
    # have loads (2, 4); the planned cut [2, 3] has loads (5, 1) and is kept out.
    counts = Int64[2, 3, 1]
    uniform = ext._dcp_uniform_layout(3, 2)
    planned = ext._dcp_balanced_layout(counts, 2, 1)
    @test uniform == [1, 3] && planned == [2, 3]
    @test ext._dcp_rebalance_loads(counts, uniform, planned) ==
          (previous_max = 4, max = 5, total = 6, adopt = false)
    # A strictly lower maximum is adopted: loads (10, 0) become (5, 5).
    counts = Int64[5, 5, 0, 0]
    planned = ext._dcp_balanced_layout(counts, 2, 1)
    @test planned == [1, 4]
    @test ext._dcp_rebalance_loads(counts, [2, 4], planned) ==
          (previous_max = 10, max = 5, total = 10, adopt = true)
    # An equal maximum or an unchanged layout moves nothing.
    @test !ext._dcp_rebalance_loads(Int64[0, 0, 10, 0, 0, 0, 0, 2], [4, 8], [3, 8]).adopt
    @test !ext._dcp_rebalance_loads(counts, [1, 4], [1, 4]).adopt

    rng = Random.Xoshiro(0x5d15)
    bounded = 0
    for trial = 1:600
        P = rand(rng, 2:6)
        w = rand(rng, 1:2)
        n = rand(rng, (P*w):24)
        counts = if trial % 5 == 0
            zeros(Int64, n)
        elseif trial % 5 == 1
            spike = zeros(Int64, n)
            spike[rand(rng, 1:n)] = rand(rng, 1:1000)
            spike
        else
            Int64.(rand(rng, 0:9, n))
        end
        layout = ext._dcp_balanced_layout(counts, P, w)
        expected, clamped = oracle_layout(counts, P, w)
        @test layout == expected
        @test layout isa Vector{Int} && length(layout) == P && last(layout) == n
        widths = diff([0; layout])
        @test all(>=(w), widths) && sum(widths) == n
        @test ext._dcp_check_layout(layout, n, P, w) === nothing
        loads = oracle_loads(counts, layout)
        @test ext._dcp_layout_loads(counts, layout) == loads
        @test sum(loads) == sum(counts)
        current = ext._dcp_uniform_layout(n, P)
        decision = ext._dcp_rebalance_loads(counts, current, layout)
        current_loads = oracle_loads(counts, current)
        @test decision.previous_max == maximum(current_loads)
        @test decision.max == maximum(loads) && decision.total == sum(counts)
        @test decision.adopt == (layout != current && maximum(loads) < maximum(current_loads))
        T = sum(counts)
        if T > 0 && !clamped
            # max load < T/P + max(counts), in exact integer form.
            @test P * maximum(loads) < T + P * maximum(counts)
            bounded += 1
        end
    end
    @test bounded > 0

    # The uniform construction layout reproduces the closed-form rank bounds.
    for P = 2:7, n = P:40
        layout = ext._dcp_uniform_layout(n, P)
        @test all(r -> ext._dcp_layout_bounds(layout, r) == ext._dcp_bounds(n, r, P), 0:(P-1))
        @test ext._dcp_check_layout(layout, n, P, 1) === nothing
        n ÷ P >= 2 && @test ext._dcp_check_layout(layout, n, P, 2) === nothing
    end

    # Host and device-code owner lookups agree with a linear scan.
    for trial = 1:200
        P = rand(rng, 2:6)
        n = rand(rng, P:30)
        interior = sort(Random.randperm(rng, n - 1)[1:(P-1)])
        layout = [interior; n]
        @test ext._dcp_check_layout(layout, n, P, 1) === nothing
        for cell = 1:n
            owner = oracle_owner(layout, cell)
            @test ext._dcp_layout_owner(layout, cell) == owner
            @test ext._dcp_layout_rank(layout, cell) == owner
            lower, upper = ext._dcp_layout_bounds(layout, owner)
            @test lower <= cell <= upper
        end
    end

    @test_throws ArgumentError ext._dcp_check_layout([3, 3, 8], 8, 3, 1)
    @test_throws ArgumentError ext._dcp_check_layout([5, 3, 8], 8, 3, 1)
    @test_throws ArgumentError ext._dcp_check_layout([3, 7], 8, 2, 1)
    @test_throws ArgumentError ext._dcp_check_layout([3, 9], 8, 2, 1)
    @test_throws ArgumentError ext._dcp_check_layout([3, 5, 8], 8, 2, 1)
    @test_throws ArgumentError ext._dcp_check_layout([1, 8], 8, 2, 2)
    @test_throws ArgumentError ext._dcp_check_layout([0, 8], 8, 2, 1)
    @test_throws ArgumentError ext._dcp_check_layout(Int32[3, 8], 8, 2, 1)
    @test_throws ArgumentError ext._dcp_check_layout([typemin(Int), 8], 8, 2, 1)

    # Field remap conservation: overlaps of each source slab with every target
    # slab sum to the source width, and receive offsets stay in the target.
    for trial = 1:200
        n = rand(rng, 4:30)
        source_layout, target_layout = map(1:2) do _
            P = rand(rng, 2:min(6, n))
            [sort(Random.randperm(rng, n - 1)[1:(P-1)]); n]
        end
        for s in eachindex(source_layout)
            src = ext._dcp_layout_bounds(source_layout, s - 1)
            total = 0
            for t in eachindex(target_layout)
                tgt = ext._dcp_layout_bounds(target_layout, t - 1)
                cells, send_offset, receive_offset = ext._dcp_restart_overlap(src, tgt)
                @test cells >= 0
                if cells > 0
                    @test 0 <= send_offset && send_offset + cells <= src[2] - src[1] + 1
                    @test 0 <= receive_offset && receive_offset + cells <= tgt[2] - tgt[1] + 1
                end
                total += cells
            end
            @test total == src[2] - src[1] + 1
        end
        widths = ext._dcp_layout_widths(target_layout)
        @test widths isa Vector{Cint} && sum(widths) == n
    end
end
end
