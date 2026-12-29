# Physical comparison with the exact spectral derivative of a single Fourier pair.
include("../../setup.jl")
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
const changed = only(ARGS) == "revised"
@assert changed || only(ARGS) == "original"
cu(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)

function build(A, axis, budget)
    p = ParticleSet{2,Float64}(0; q = 0, m = 1)
    ions = ParticleSet{2,Float64}(
        map(cu, p.x),
        map(cu, p.v),
        cu(p.weight),
        cu(p.id),
        cu(p.tag),
        p.q,
        p.m,
    )
    E = (cu(zeros(3, 3)), cu(zeros(3, 3)), cu(A))
    L = axis == 1 ? (3.0, 3 * 0x1p64) : (3 * 0x1p64, 3.0)
    init!(cuda_implicit_empic(size(A), L, ions; E, dt = 1, c = 0x1p-44, max_iterations = budget))
end

function check(A, axis, budget)
    st = build(A, axis, budget)
    before = cuda_implicit_em_host_snapshot(st)
    # With E unchanged the exact magnetic target is fixed. Test the
    # nearest possible Float64 at every node, including refused trials.
    kx, ky = map(x -> BigFloat(Array(x)[2]) / sqrt(BigFloat(3)), st.g.k)
    dx(a) = kx .* (circshift(a, (-1, 0)) .- circshift(a, (1, 0)))
    dy(a) = ky .* (circshift(a, (0, -1)) .- circshift(a, (0, 1)))
    a = BigFloat.(A)
    best = maximum(x -> abs(x - BigFloat(Float64(x))), vcat(vec(dx(a)), vec(dy(a))))
    try
        step!(st)
    catch ex
        ex isa ArgumentError || rethrow()
        @test isequal(before, cuda_implicit_em_host_snapshot(st))
        changed && @test best > 64eps()
        return nothing
    end
    saved = cuda_implicit_em_host_snapshot(st)
    if changed
        @test best <= 64eps()
        @test A == saved.fields.E[3]
    end
    e = BigFloat.(saved.fields.E[3])
    bx, by = map(x -> BigFloat.(x), saved.fields.B[1:2])
    fx = bx .+ dy(a .+ e) ./ 2
    fy = by .- dx(a .+ e) ./ 2
    f = max(maximum(abs, fx), maximum(abs, fy))
    d = maximum(abs, dx(bx) .+ dy(by))
    g = maximum(abs, e .- a .- BigFloat(0x1p-89) .* (dx(by) .- dy(bx)))
    ok = max(f, g) <= 64eps() && d <= 256eps()
    @test saved.latest.faraday <= 64eps()
    @test isequal(saved, cuda_implicit_em_host_snapshot(step!(st; dt = 0)))
    return (;
        ok,
        f = Float64(f),
        g = Float64(g),
        d = Float64(d),
        reported = saved.latest.faraday,
        leakage = Float64(by[2, 3]),
        actual = Float64(by[2, 2]),
    )
end

function study(budget)
    total = passed = missed = 0
    maxerror = 0.0
    for axis in (1, 2), profile = 0:5, q in (0, 6, 8, 11, 14), line = 1:3
        A = zeros(3, 3)
        a = axis == 1 ? A : transpose(A)
        level = ldexp(1.0, q)
        profile == 0 && (a[:, line] .= [level, 0, 0])
        profile == 1 && (a[:, line] .= [0, level, 0])
        profile == 2 && (a[:, line] .= [level, 0, -level])
        profile == 3 && (a[:, line] .= [0, level, -level])
        profile == 4 && (a[line, :] .= level; a[1, 1] = 0)
        profile == 5 && (a[:, line] .= [level, 0, 0]; a[1, mod1(line + 1, 3)] = eps() * 1024)
        got = check(A, axis, budget)
        total += 1
        if got !== nothing
            maxerror = max(maxerror, got.f)
            passed += got.ok
            missed += !got.ok
        end
        if axis == 1 && profile == 0 && q == 8 && line == 2
            println((; budget, axis, profile, q, line, got))
            flush(stdout)
            @test got !== nothing
            if changed
                @test got.ok && iszero(got.leakage)
            else
                @test !got.ok && !iszero(got.leakage)
            end
        end
    end
    println((; budget, total, passed, missed, refused = total - passed - missed, maxerror))
    @test total == 180
    if changed
        @test missed == 0
        @test passed == 96
    else
        @test missed > 0
    end
end
@testset "One Fourier pair per axis, separated pulse locations" begin
    setprecision(BigFloat, 384) do
        for budget in (1, 2)
            study(budget)
        end
    end
end
