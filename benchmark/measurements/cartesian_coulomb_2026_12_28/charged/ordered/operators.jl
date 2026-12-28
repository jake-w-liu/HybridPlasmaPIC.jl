# Use the existing five-particle angular integrals and electric map.
include(joinpath(@__DIR__, "..", "portable", "moments.jl"))
BLAS.set_num_threads(1)
const FREQ = (16.0, 2.0, 0.0)
const THETA = 1 / 16

# In one component C_ij = E[v_i v_j]. Attenuation multiplies C_ij by
# a_i a_j. The variance increment is diagonal and occurs independently
# in both transverse components. The generator uses time in units of SPAN.
function bathmatrix(k, gen; frequency = FREQ, temperature = THETA)
    h = SPAN / k
    loss = [j <= 3 ? frequency[1] : frequency[2] for j = 1:5] .* h
    B = zeros(NVAR, NVAR)
    B[1, 1] = gen ? 0 : 1
    factor(a) = gen ? -a : exp(-a)
    for i = 1:5
        B[i+1, i+1] = factor(loss[i])
        for j = 1:5
            for (first, count) in ((6, 1), (31, 2))
                row = first + 5(j - 1) + i
                B[row, row] = factor(loss[i] + loss[j])
                if i == j
                    variance = gen ? 2loss[i] : -expm1(-2loss[i])
                    B[row, 1] = count * temperature * variance / MASS[i]
                end
            end
        end
    end
    return B
end

function theory(steps; swap = false, nofield = false, noscatter = false, kwargs...)
    gen = iszero(steps)
    k = gen ? 1 : steps
    combine(A, B) = gen ? A + B : A * B
    B = bathmatrix(k, gen; kwargs...)
    edge(i, j, s) = event(i, j, s / k, gen)
    a, b, x = RATE
    A = zeros(NVAR, NVAR)
    X = zeros(NVAR, NVAR)
    for (i, j, l) in PERMS
        A += combine(edge(l, i, a), combine(edge(j, l, a), edge(i, j, a))) / 6
        for (p, q) in ((4, 5), (5, 4))
            X += combine(edge(l, p, 1.5x), combine(edge(j, q, 3x), edge(i, p, 1.5x))) / 12
        end
    end
    C = combine(X, combine(edge(4, 5, b), A))
    post = noscatter ? B : swap ? combine(B, C) : combine(C, B)
    result = map(PLANES) do sign
        M = combine(post, electric(nofield ? 0 : sign, k, gen))
        y = (gen ? exp(M) : M^k) * initial()
        outputs(y)
    end
    return hcat(result...)
end

const EXACT = theory(0)
const FINITE = map(theory, LEVELS)
const WRONG_ORDER = map(
    f -> theory(first(LEVELS); f...),
    (
        (; swap = true),
        (; nofield = true),
        (; noscatter = true),
        (; temperature = 0.0),
        (; frequency = (0.0, 0.0, 0.0)),
    ),
)
function verify_theory()
    @testset "Field, two bath rates, self and cross collisions" begin
        for k in (0, LEVELS...)
            @test theory(k; frequency = (0.0, 0.0, 0.0)) ≈ predict(k) rtol = 1e-13
        end
        for k in LEVELS
            B = bathmatrix(k, false)
            @test B^k ≈ exp(bathmatrix(1, true)) rtol = 1e-13
        end
        for observable in (drift, signal)
            errors = [abs(observable(m) - observable(EXACT)) for m in FINITE]
            order = power(LEVELS, errors)
            println((; observable, errors, order, reference = observable(EXACT)))
            @test 0.70 <= order <= 1.20
        end
        println((; control_separation = [maximum(abs, m - first(FINITE)) for m in WRONG_ORDER]))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    verify_theory()
end
