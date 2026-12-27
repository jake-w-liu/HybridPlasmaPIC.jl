using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

function check_fields(T, ::Val{D}, axis, parent) where {D}
    n = ntuple(d -> d == axis ? 4 : 2, D)
    g = FourierGrid(n, ntuple(_ -> one(T), D))
    A = T === Float64 ? ldexp(T(1 + 76 / 256), 57) : ldexp(T(1 + 70 / 256), 28)
    U = T[0, A, 0, -A]
    vals = [U[I[axis]] for I in CartesianIndices(n)]
    F = ntuple(d -> d == axis ? vals : zeros(T, n), 3)
    rho = zeros(T, n)
    for name in (:electric, :magnetic, :current)
        result = if name === :current
            H._empic_correct_current!(map(similar, F), F, rho, rho, g, T(0.125))
        else
            H._spectral_divergence_project!(map(copy, F), name === :electric ? rho : nothing, g)
        end
        peak = maximum(abs, result[axis])
        println((; T, D, axis, name, peak, residual = peak * g.kvec[axis][2]))
        if !parent
            @test all(iszero, result)
        end
    end
    if D == 1
        species = [ParticleSet{1,T}(1; q, m = 1) for q in (-1, 1)]
        species[2].id[1] = 2
        st = PairedEMPICStepper(
            g,
            species;
            pair_rate = 1,
            pair_capacity = 1,
            pair_weight = 1,
            velocity = (0, 0, 0),
            birth_limit = 1,
            birth_tag = 1,
            seed = 17,
            n_sub = 1,
        )
        copyto!(st.inner.E[1], vals)
        init!(st, species)
        println((; T, accepted = st.inner.E[1], v = species[1].v[1]))
        if parent
            @test maximum(abs, st.inner.E[1]) == T(32)
        else
            @test all(iszero, st.inner.E[1])
        end
    end
end
@testset "Projection on a four-cell standing wave" begin
    println((; julia = VERSION, machine = Sys.MACHINE))
    for T in (Float32, Float64), D = 1:3, axis = 1:D
        check_fields(T, Val(D), axis, "--parent" in ARGS)
    end
end

function diagonal(T, D, old)
    # Removing a huge parallel seed must give the same projection as
    # starting at zero. Two and three equal components need no FFT.
    a = T === Float64 ? ldexp(T(1 + 76 / 256), 57) : ldexp(T(1 + 70 / 256), 28)
    k = ntuple(_ -> T(2pi), D)
    seed = ntuple(_ -> complex(a, -a), D)
    src = Complex{T}(1, 2)
    exact = complex(T(2 / (Q(first(k)) * D)), T(-1 / (Q(first(k)) * D)))
    actual = H._spectral_project_mode(seed, k, src, one(T))
    println((; T, D, expected = exact, found = first(actual)))
    if !old
        @test all(==(exact), actual)
    end
end
@testset "Oblique modes" begin
    for T in (Float32, Float64), D = 2:3
        diagonal(T, D, "--parent" in ARGS)
    end
end
