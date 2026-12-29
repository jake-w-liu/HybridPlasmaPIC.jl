using HybridPlasmaPIC, LinearAlgebra
import CUDA
@assert CUDA.functional() && CUDA.cuFFT.functional()
@assert VERSION >= v"1.13" && BLAS.get_num_threads() == 1 && Threads.nthreads() == 1
CUDA.allowscalar(false)
@show VERSION pkgversion(CUDA) pathof(HybridPlasmaPIC)
cu(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function check(power, q, pl; marker = false, budget = 2, orientation = 1)
    p = ParticleSet{2,Float64}(Int(marker); q = 0, m = 1)
    ps = ParticleSet{2,Float64}(
        map(cu, p.x),
        map(cu, p.v),
        cu(p.weight),
        cu(p.id),
        cu(p.tag),
        p.q,
        p.m,
    )
    E = ntuple(d -> zeros(3, 3), 3)
    a = orientation == 1 ? E[3] : transpose(E[3])
    a[1, pl] = ldexp(1.0, q)
    L = ntuple(d -> d == orientation ? 3.0 : ldexp(3.0, power), 2)
    st = init!(
        cuda_implicit_empic(
            (3, 3),
            L,
            ps;
            E = map(cu, E),
            dt = 1,
            c = 0x1p-44,
            max_iterations = budget,
        ),
    )
    prior = cuda_implicit_em_host_snapshot(st)
    @assert prior.fields.E == E
    try
        step!(st)
    catch ex
        ex isa ArgumentError || rethrow()
        @assert isequal(prior, cuda_implicit_em_host_snapshot(st))
        return :rejected
    end
    f = cuda_implicit_em_host_snapshot(st)
    @assert isequal(f, cuda_implicit_em_host_snapshot(step!(st; dt = 0)))
    kx, ky = map(x -> BigFloat(Array(x)[2]) / sqrt(BigFloat(3)), st.g.k)
    dx(b) = kx .* (circshift(b, (-1, 0)) .- circshift(b, (1, 0)))
    dy(b) = ky .* (circshift(b, (0, -1)) .- circshift(b, (0, 1)))
    e0 = BigFloat.(E[3])
    e = BigFloat.(f.fields.E[3])
    bx, by = map(b -> BigFloat.(b), f.fields.B[1:2])
    faraday = max(maximum(abs, bx .+ dy(e0 .+ e) ./ 2), maximum(abs, by .- dx(e0 .+ e) ./ 2))
    divB = maximum(abs, dx(bx) .+ dy(by))
    ampere = maximum(abs, e .- e0 .- BigFloat(0x1p-89) .* (dx(by) .- dy(bx)))
    if max(faraday, ampere) > 64eps() || divB > 256eps()
        return (;
            power,
            q,
            pl,
            marker,
            budget,
            orientation,
            f.schema,
            f.latest.iterations,
            exactE = E == f.fields.E,
            faraday = Float64(faraday),
            ampere = Float64(ampere),
            divB = Float64(divB),
            reported = (f.latest.faraday, f.latest.ampere, f.latest.magnetic_divergence),
        )
    end
    return :passed
end
setprecision(BigFloat, 384) do
    for (marker, power) in
        ((false, 48), (false, 24), (false, 0), (false, 64), (true, 64), (true, 48))
        bad = 0
        accepted = 0
        firstbad = nothing
        for q in (11, 8, 14), pl in (2, 1, 3), orientation in (1, 2)
            r = check(power, q, pl; marker, orientation)
            if r === :passed
                accepted += 1
            elseif r !== :rejected
                bad += 1
                isnothing(firstbad) && (firstbad = r)
            end
        end
        @show marker power accepted bad firstbad
        flush(stdout)
    end
end
