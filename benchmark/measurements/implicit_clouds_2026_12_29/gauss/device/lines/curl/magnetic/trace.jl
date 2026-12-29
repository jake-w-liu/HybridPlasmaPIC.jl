# Run against the baseline and the candidate from their respective roots.
# The accepted and rejected proposals are differentiated on the host only
# after the production solver has finished on the device.
include("../setup.jl")

module CurlSweep
using HybridPlasmaPIC, Test
import CUDA
resident(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function vacuum(T)
    p = ParticleSet{2,T}(0; q = 0, m = 1)
    return ParticleSet{2,T}(
        map(resident, p.x),
        map(resident, p.v),
        resident(p.weight),
        resident(p.id),
        resident(p.tag),
        p.q,
        p.m,
    )
end

# The two nonzero entries in each row of a three-point spectral derivative
# have opposite signs. Difference the samples before multiplying by k.
function direct(f, seed, L, c, h)
    E, B = map(v -> map(a -> Float64.(Array(a)), v), (f.E, f.B))
    @assert all(a -> all(iszero, a), (E[1], E[2], B[3], map(Array, f.J)...))
    k = map(l -> pi / (Float64(l) * sinpi(1 / 3)), L)
    peak = 0.0
    for i = 1:3, j = 1:3
        ip, im = mod1(i + 1, 3), mod1(i - 1, 3)
        jp, jm = mod1(j + 1, 3), mod1(j - 1, 3)
        dx(a) = k[1] * (Float64(a[ip, j]) - Float64(a[im, j]))
        dy(a) = k[2] * (Float64(a[i, jp]) - Float64(a[i, jm]))
        rx = B[1][i, j] + h / 2 * (dy(E[3]) + dy(seed))
        ry = B[2][i, j] - h / 2 * (dx(E[3]) + dx(seed))
        rz = (E[3][i, j] - seed[i, j]) - h / 2 * c^2 * (dx(B[2]) - dy(B[1]))
        peak = max(peak, abs(rx), abs(ry), abs(rz))
    end
    return peak
end

function sweep(T, variable_dt)
    n = (3, 3)
    level = T(eps(T) / eps(Float64))
    c = T(T === Float32 ? 0x1p-20 : 0x1p-32)
    accepted = rejected = storage = bad_accept = bad_reject = 0
    worst = 0.0
    gap = Inf
    for axis in (1, 2),
        location = 1:3,
        direction in (-1, 1),
        divisor in (64, 16, 8, 4, 2, 1),
        h in (1, 2, 4, 8, 16, 32)

        L = ntuple(d -> T(3 * (d == axis ? 0x1p58 : 0x1p-7)), 2)
        E = ntuple(_ -> zeros(T, n), 3)
        a = axis == 1 ? E[3] : transpose(E[3])
        a[:, 1] .= direction * eps(T) / divisor
        a[location, :] .= level
        st = init!(
            cuda_implicit_empic(
                n,
                L,
                vacuum(T);
                dt = variable_dt ? 1 : h,
                variable_dt,
                c,
                E = map(resident, E),
            ),
        )
        @assert map(Array, st.fields.E) == E
        passed = try
            step!(st; dt = h)
            true
        catch err
            if err isa ArgumentError && occursin("category 8", err.msg)
                storage += 1
                first_error = Array(st.status)
                @assert iszero(st.step) && map(Array, st.fields.E) == E
                _, index, code = first_error
                # This empty transverse input uses the local E update,
                # which stores its correction in the ninth output lane.
                @assert code in (3, 12) && T === Float32
                K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
                mask = only(Array(st.fourier.varied))
                @assert K._cpem_raw_axis(mask, 3) && K._cpem_local_electric(mask, 3)
                @assert K._cpem_local_update(mask, map(Array, st.g.k), Float64(h), Float64(c)^2)
                @assert all(iszero, Array(st.candidate.Jraw[3]))
                old = Float64(E[3][index])
                correction = real(Array(st.fourier.output)[index+8*9]) / 9
                endpoint = old + correction
                val = code == 3 ? endpoint : (old + Float64(T(endpoint))) / 2
                @assert 0 < abs(val) < floatmin(T) && abs(T(val)) < floatmin(T)
                println((;
                    T,
                    variable_dt,
                    axis,
                    location,
                    direction,
                    divisor,
                    h,
                    index,
                    code,
                    old,
                    correction,
                    val,
                    message = err.msg,
                ))
                continue
            end
            err isa ArgumentError && occursin("Maxwell residual", err.msg) || rethrow()
            false
        end
        f = passed ? st.fields : st.candidate
        error = direct(f, E[3], L, Float64(c), h) / eps(T)
        gap = min(gap, abs(error - 64))
        if passed
            accepted += 1
            bad_accept += error > 64
            worst = max(worst, error)
        else
            rejected += 1
            bad_reject += error <= 64
            @assert iszero(st.step) && map(Array, st.fields.E) == E
        end
    end
    println((; T, variable_dt, accepted, rejected, storage, bad_accept, bad_reject, worst, gap))
    flush(stdout)
    @test accepted + rejected + storage == 432
    @test gap > 1e-4
    if ARGS == ["baseline"]
        @test bad_accept > 0 && bad_reject > 0
    else
        @test iszero(bad_accept) && iszero(bad_reject)
    end
end

@testset "Transverse level and pulse sweep" begin
    for T in (Float64, Float32), variable in (false, true)
        sweep(T, variable)
    end
end
end
