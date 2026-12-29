using HybridPlasmaPIC, LinearAlgebra, Test, FFTW
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const hd = joinpath(
    pkgdir(HybridPlasmaPIC),
    "benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/response/correction",
)

Base.include_string(
    @__MODULE__,
    first(split(read(joinpath(hd, "split.jl"), String), "function compare(T")),
)
Base.include_string(
    @__MODULE__,
    "function independent" * first(
        split(
            last(
                split(
                    read(joinpath(hd, "fixed", "opposite", "axial.jl"), String),
                    "function independent",
                ),
            ),
            "function gained",
        ),
    ),
)
@assert Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
@assert abspath(pathof(H)) == abspath(joinpath(pwd(), "src", "HybridPlasmaPIC.jl"))
function loadcase(row)
    T, pow, k, kind, s, forcing, h, e = split(row, ",")[1:8]
    tt = T == "Float32" ? Float32 : Float64
    st, ps, dt = varying(
        tt,
        (3,),
        parse(Int, pow),
        1,
        parse(Int, s),
        Symbol(kind),
        parse(Int, h),
        parse(Bool, forcing),
        parse(Int, k),
    )
    step!(st, ps, dt)
    return st, ps, ldexp(dt, -parse(Int, e))
end
failed = filter(
    s ->
        startswith(s, "Float") && occursin(",false,", s) && occursin(",unresolved_line_search,", s),
    readlines(joinpath(@__DIR__, "scan0.txt")),
)
