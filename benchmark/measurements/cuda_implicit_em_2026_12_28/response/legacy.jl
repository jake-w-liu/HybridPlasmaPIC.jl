using HybridPlasmaPIC, Serialization, Test
include(joinpath(pkgdir(HybridPlasmaPIC), "benchmark", "cuda_spectral_implicit_wave.jl"))
const action, folder = ARGS
@assert action in ("write", "read")
action == "write" && mkdir(folder)
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
function homogeneous(T, case)
    n = (5,)
    function pop(q, m, w, u)
        p = ParticleSet{1,T}(5; q, m)
        p.x[1] .= 0:4
        p.weight .= w
        p.v[2] .= u
        resident(p)
    end
    make(rows; kw...) = cuda_implicit_empic(n, T.(n), rows; kw...)
    case == :base && return make(pop(-1, 1, 1, 0.125); dt = 0.125, background_charge = 1)
    case == :fixed &&
        return make([pop(-1, 1, 1, 0.125), pop(1, 1, 1, -3)]; dt = 0.125, mobile = (true, false))
    case == :pair && return make([pop(-1, 1, 0.5, 0.125), pop(1, 1, 0.5, -0.125)]; dt = 0.125)
    case == :vacuum && return make(pop(0, 1, 0, 0.125); dt = 0.125)
    case == :wave && return wave((9,), T, 0.125)
    if case in (:ampere, :faraday)
        a, b = T(0.5 / eps(T)), T(1 / eps(T) + 4)
        high, low = fill(b, 3), T[a+1, a, a]
        electric = case == :ampere
        E = ntuple(d -> resident(d == 2 ? (electric ? low : high) : zeros(T, 3)), 3)
        B = ntuple(d -> resident(d == 3 ? (electric ? high : low) : zeros(T, 3)), 3)
        h, c = electric ? (1, 1 / 8) : (1 / 64, 8)
        return cuda_implicit_empic(
            (3,),
            (T(2pi / sqrt(3)),),
            resident(ParticleSet{1,T}(0; q = 0, m = 1));
            dt = h,
            c,
            E,
            B,
        )
    end
    if case in (:valid, :invalid)
        driven = pop(-1, 2.0^79, eps(T), 1.0)
        tracer = pop(1024, 1, 0.0, 0.0)
        E = ntuple(d -> resident(fill(T(d == 2), n)), 3)
        return make(
            [driven, tracer];
            dt = 1,
            E,
            background_charge = eps(T),
            nonlinear_atol = case == :valid ? 512eps(T) : 64eps(T),
            max_iterations = 3,
        )
    end
end
function writeold(T, case)
    st = init!(homogeneous(T, case))
    for phase = 0:1
        key = joinpath(folder, string(T, "-", case, "-", phase))
        s = snapshot(st)
        @test s.schema === 1 && s.step === phase
        @test !haskey(s, :relaxation)
        save_checkpoint(key * ".raw", st)
        archive_run(key * ".archive", st; rng_seed = 871)
        println((; T, case, phase, iterations = phase == 0 ? 0 : st.latest.iterations))
        phase == 0 && step!(st)
    end
end
function readold(T, case)
    for phase = 0:1
        key = joinpath(folder, string(T, "-", case, "-", phase))
        original = deserialize(key * ".raw")
        @test original.schema === 1 && original.step === phase
        expected = phase == 1 && case in (:invalid, :ampere, :faraday) ? :reject : :recover
        for (ext, restore) in ((".raw", load_checkpoint!), (".archive", load_archive!))
            st = init!(homogeneous(T, case))
            before = snapshot(st)
            @test before.schema === 2
            if expected == :reject
                reason = case == :invalid ? "iteration limit" : "Maxwell residual"
                @test_throws reason restore(st, key * ext)
                @test isequal(snapshot(st), before)
            else
                @test restore(st, key * ext) === st
                @test isequal(snapshot(st), original)
                @test isequal(snapshot(step!(st; dt = 0)), original)
                if phase == 0 && !(case in (:invalid, :ampere, :faraday))
                    next = deserialize(joinpath(folder, string(T, "-", case, "-1.raw")))
                    @test isequal(snapshot(step!(st)), next)
                end
                if phase == 0
                    init!(st)
                    @test snapshot(st).schema === 2
                end
            end
            println((; T, case, phase, ext, expected))
        end
    end
end
@testset "Original schema 1 numerical map $action" begin
    for T in (Float64, Float32),
        case in (:base, :fixed, :pair, :vacuum, :valid, :invalid, :wave, :ampere, :faraday)

        if action == "write"
            writeold(T, case)
        else
            readold(T, case)
        end
    end
end
