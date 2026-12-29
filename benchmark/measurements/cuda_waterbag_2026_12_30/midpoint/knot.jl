module PlaneKnot
using Test, LinearAlgebra
BLAS.set_num_threads(1)
@assert VERSION >= v"1.13" && Threads.nthreads() == BLAS.get_num_threads() == 1
const Q = Rational{BigInt}

function geometry(T, mode)
    @assert mode in (:adjacent, :exact)
    h = mode == :adjacent ? nextfloat(one(T)) : one(T)
    left = mode == :adjacent ? T(2.5) + 2eps(T) : prevfloat(T(2.5))
    right = nextfloat(left)
    mid = 5Q(h) / 2
    @assert Q(left) < mid <= Q(right)
    # True quotient, ties up. Nodes are zero based.
    node(x) = floor(Int, Q(x) / Q(h) + 1 // 2)
    nodes = (node(left), node(right))
    @assert nodes == (2, 3)
    rho = zeros(T, 8)
    rho[3] = 1
    rho[4] = -1
    # Direct odd spectral derivative solution on 8 nodes.
    k = 2pi / (8Float64(h))
    kernel(d) = sum(m -> sinpi(m * d / 4) / (m * k), 1:3) / 4
    E = [kernel(j - 2) - kernel(j - 3) for j = 0:7]
    return (; h, left, right, mid, nodes, rho, E)
end
function audit()
    @testset "Nearest-node geometry from exact represented lengths" for T in (Float32, Float64)
        for mode in (:adjacent, :exact)
            g = geometry(T, mode)
            x = (g.left, g.right)
            # Evaluate the arithmetic of the native branch of
            # ext/cuda_hybrid/cartesian_kernels.jl on the CPU.
            quotient = x ./ g.h
            rounded = map(s -> floor(Int, s) + Int(s - floor(s) >= T(0.5)), quotient)
            fma_nodes = map(z -> 2 + Int(fma(-T(2.5), g.h, z) >= 0), x)
            println((;
                T,
                mode,
                g.h,
                x,
                quotient,
                left_gap = Q(g.left) - g.mid,
                right_gap = Q(g.right) - g.mid,
                rounded,
                exact = g.nodes,
                fma_nodes,
                field = g.E[3],
            ))
            @test rounded == (mode == :adjacent ? (3, 3) : (2, 3))
            @test fma_nodes == g.nodes
            @test g.E[3] == g.E[4] > 0.4
            @test Q(8g.h) / 8 == Q(g.h)
            @test Q(g.h) / Q(g.h) == 1
            @test all(z -> 0 < z < 8g.h, x)
        end
    end
end
end
if abspath(PROGRAM_FILE) == @__FILE__
    PlaneKnot.audit()
end
