module ZeroFieldProof
using HybridPlasmaPIC, Test
using Serialization: serialize
@assert VERSION >= v"1.13"
const BEFORE = get(ARGS, 1, "after") == "before"

function revised(r; changes...)
    data = (; changes...)
    typeof(r)(map(k -> get(data, k, getfield(r, k)), fieldnames(typeof(r)))...)
end
function opening(T)
    ps = [ParticleSet{1,T}(1; q, m = 1) for q in (-1, 1)]
    ps[1].v[2][1] = 0.5
    st = ImplicitEMPICStepper(FourierGrid((5,), (T(5),)), CIC(), ps)
    init!(st, ps)
    step!(st, ps, eps(T))
    st
end
@testset "Field-free work and residuals" for T in (Float32, Float64)
    s = opening(T)
    r = s.last_report
    @test iszero(r.newton_iterations)
    @test all(a -> all(iszero, a), (s.fields.E..., s.fields.B...))
    @test maximum(abs, s.fields.J[2]) == T(0.5)
    @test iszero(r.delta_field)
    z = zero(r.delta_kinetic)
    u, w = one(z), Rational{BigInt}(eps(T))^2
    failures = (
        revised(r; particle_work = u, defects = (-u, u, z, z)),
        revised(r; raw_work = w, current_work = w, defects = (z, -w, z, w)),
        revised(r; velocity_residual = eps(T)),
        revised(r; magnetic_residual = eps(T)),
    )
    saved = HybridPlasmaPIC._checkpoint_state(s, s.owners)
    mktempdir() do dir
        path = joinpath(dir, "bad")
        for report in failures
            s.last_report = report
            if BEFORE
                @test step!(s, s.owners, 0) === s
                @test implicit_em_diagnostics(s).last_report.defects == report.defects
            else
                @test_throws ArgumentError step!(s, s.owners, 0)
                @test_throws ArgumentError implicit_em_diagnostics(s)
            end
            s.last_report = r
            serialize(path, (; saved..., last_report = report))
            if BEFORE
                @test load_checkpoint!(s, s.owners, path) === s
                s.last_report = r
            else
                @test_throws ArgumentError load_checkpoint!(s, s.owners, path)
            end
            @test s.step[] == 1 && s.time[] == eps(T) && !s.busy
        end
    end
    @test step!(s, s.owners, 0) === s
end
end
