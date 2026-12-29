using HybridPlasmaPIC, LinearAlgebra
const H = HybridPlasmaPIC
@show VERSION pathof(HybridPlasmaPIC) BLAS.get_num_threads() Threads.nthreads()
@assert realpath(pathof(HybridPlasmaPIC)) == realpath(joinpath(pwd(), "src", "HybridPlasmaPIC.jl"))
@assert VERSION >= v"1.13" && !haskey(ENV, "PMI_RANK")
function baseinput!(scratch, field::Array{T,D}, ::Val{d}) where {D,T,d}
    d > D && return field
    input = field
    for j in axes(field, d)
        plane = selectdim(field, d, j)
        level = first(plane)
        iszero(level) && continue
        bound = sqrt(eps(T)) * abs(level)
        all(x -> abs(x - level) <= bound, plane) || continue
        input === field && (input = copyto!(scratch, field))
        selectdim(input, d, j) .-= level
    end
    return input
end

function basecurl!(out, fields, g::FourierGrid{D}, scratch) where {D}
    D == 1 && return curl!(out, fields, g)
    reduced = ntuple(Val(3)) do d
        baseinput!(scratch[d], fields[d], Val(d))
    end
    return curl!(out, reduced, g)
end

function timepair(f, o, x, g, s, batch)
    f(o, x, g, s)
    t = @timed for _ = 1:batch
        f(o, x, g, s)
    end
    return t.time * 1e9 / batch, t.bytes / batch
end
med(x) = sort(x)[(length(x)+1)÷2]
function measure(n, T, biased)
    g = FourierGrid(n, T.(n))
    field = ntuple(d -> reshape([T(sinpi(2i / n[1] + d)) for i = 1:prod(n)], n), 3)
    biased && (field[3] .+= T(2)^(precision(T) - 4))
    old, new, scratch = ntuple(_ -> map(similar, field), 3)
    k = prod(n) > 4096 ? 20 : 300
    oldt = Float64[]
    newt = Float64[]
    olda = Float64[]
    newa = Float64[]
    for _ = 1:11
        for check in (true, false)
            t, b =
                check ? timepair(basecurl!, old, field, g, scratch, k) :
                timepair(H._implicit_em_curl!, new, field, g, scratch, k)
            push!(check ? oldt : newt, t)
            push!(check ? olda : newa, b)
        end
    end
    @assert biased || old == new
    println((;
        n,
        T,
        biased,
        ns = (med(oldt), med(newt)),
        allocated = (med(olda), med(newa)),
        ratio = med(newt) / med(oldt),
    ))
    flush(stdout)
end
for n in ((11,), (7, 11), (1025,), (93, 99)), T in (Float32, Float64), biased in (false, true)
    measure(n, T, biased)
end

using Test
@testset "Exact stationary transverse fields on lines and planes" begin
    for T in (Float32, Float64), n in ((7,), (11,), (17,), (7, 11))
        D = length(n)
        g = FourierGrid(n, T.(n))
        ps = ParticleSet{D,T}[]
        st = ImplicitEMPICStepper(
            g,
            CIC(),
            ps;
            c = 2,
            nonlinear_rtol = 0,
            nonlinear_atol = 128eps(T),
        )
        for fields in (st.fields.E, st.fields.B),
            d = (D+1):3,
            level in T.((-512, 512, -4608, 4608, -2^36, 2^36))

            for a in (st.fields.E..., st.fields.B...)
                fill!(a, T(0))
            end
            fill!(fields[d], level)
            init!(st, ps)
            for _ = 1:2
                step!(st, ps, T(1 / 4))
                @test all(
                    a -> a === fields[d] ? all(==(level), a) : all(iszero, a),
                    (st.fields.E..., st.fields.B...),
                )
                @test iszero(st.last_report.initial_residual)
                @test iszero(st.last_report.newton_iterations)
            end
        end
    end
end
f = joinpath(pwd(), "test", "models", "implicit_em.jl")
text = read(f, String)
Base.include_string(
    Main,
    text[first(findfirst("@testset \"Transverse vacuum", text)):prevind(
        text,
        first(findfirst("@testset \"Weak kicks", text)),
    )],
    f,
)
