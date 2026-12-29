const decisions = Bool[]
@assert VERSION >= v"1.13" && Threads.nthreads() == 1
using HybridPlasmaPIC, Test, LinearAlgebra
const H = HybridPlasmaPIC
@assert startswith(pathof(H), pwd())
function check(T, n, level, shift)
    ps = ParticleSet{1,T}[]
    g = FourierGrid((n,), (T(n),))
    s = ImplicitEMPICStepper(g, CIC(), ps)
    init!(s, ps)
    fill!(s.fields.E[1], level)
    s.fields.E[1][1] = nextfloat(level, shift)
    target = abs(BigFloat(s.fields.E[1][1]) - BigFloat(level)) * big(pi) / (n * sinpi(1 / big(n)))
    limit = 256eps(T)
    before = copy(s.fields.E[1])
    dt0 = diag = checkpoint = :unrun
    receipt = NaN
    try
        step!(s, ps, zero(T))
        dt0 = :admit
        d = implicit_em_diagnostics(s, ps)
        diag = :admit
        receipt = d.gauss
        mktempdir() do dir
            save_checkpoint(joinpath(dir, "st.chk"), s, ps)
            other = ImplicitEMPICStepper(FourierGrid((n,), (T(n),)), CIC(), ps)
            load_checkpoint!(other, ps, joinpath(dir, "st.chk"))
            @assert other.fields.E[1] == before
            checkpoint = :admit
        end
    catch e
        e isa H._ImplicitEMTrialError || rethrow()
        dt0 = e.reason
    end
    @assert s.fields.E[1] == before && s.time[] == 0 && s.step[] == 0 && !s.busy
    push!(decisions, (dt0 == :admit) == (target <= limit))
    println((;
        T,
        n,
        level,
        shift,
        ratio = Float64(target / limit),
        limit,
        receipt,
        dt0,
        diag,
        checkpoint,
    ))
end
println((VERSION, pathof(H), Threads.nthreads(), BLAS.get_num_threads()))
for (T, n, level, sh) in
    ((Float32, 7, 111, -5), (Float64, 7, 96, 5), (Float32, 17, 66, -5), (Float64, 17, 69, 5))
    for shift in (0, sign(sh) * 3, sh)
        check(T, n, T(level), shift)
    end
end
@test length(decisions) == 12 && all(decisions)
