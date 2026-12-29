module CUDAImplicitEMCurls

using HybridPlasmaPIC, Test
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)

device(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function vacuum(T, D)
    p = ParticleSet{D,T}(0; q = 0, m = 1)
    return ParticleSet{D,T}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
end

# On an odd line of three nodes this is the magnitude of either nonzero
# coefficient of the spectral differentiation matrix in physical space.
factor(dx) = pi / (3dx * sinpi(1 / 3))

function certificate(st)
    X._ces_scope(st) do
        fill!(st.status, 0)
        X._cpem_certificate!(st, st.fields, st.fields, 1.0, 1.0)
    end
end

function controls(T, D, level_axis, pulse_axis)
    n = ntuple(_ -> 3, D)
    L = ntuple(d -> T(3 * (d == pulse_axis ? 0x1p-10 : 0x1p52)), D)
    st = init!(cuda_implicit_empic(n, L, vacuum(T, D); dt = 1))
    component = 6 - level_axis - pulse_axis
    level = T(eps(T) / eps(Float64))
    for field in (st.fields.E, st.fields.B), sign in (-1, 1), divisor in (32, 8), line in (1, 2)
        pulse = sign * eps(T) / divisor
        a = zeros(T, n)
        for I in CartesianIndices(n)
            a[I] = I[level_axis] == line ? level : I[pulse_axis] == 1 ? pulse : 0
        end
        copyto!(field[component], a)
        @test step!(st; dt = 0) === st
        reference = abs(pulse) * factor(0x1p-10)
        if reference > 64eps(T)
            @test_throws "Maxwell residual" certificate(st)
        else
            @test maximum(certificate(st)) <= 64eps(T)
        end
        fill!(field[component], zero(T))
    end
end

# The solve and the independent check take different transforms. With
# the long and short axes exchanged, one solve resolves the small mode
# and the other loses it. Classify the actual stored proposal directly.
function plane(level_axis, variable_dt)
    n = (3, 3)
    L = ntuple(d -> 3 * (d == level_axis ? 0x1p58 : 0x1p-7), 2)
    E = ntuple(_ -> zeros(n), 3)
    oriented(a) = level_axis == 1 ? a : transpose(a)
    seed = oriented(E[3])
    seed[1, :] .= 1
    seed[2:3, 1] .= eps() / 8
    st = init!(
        cuda_implicit_empic(
            n,
            L,
            vacuum(Float64, 2);
            dt = 8,
            c = 0x1p-32,
            variable_dt,
            E = map(device, E),
        ),
    )
    before = cuda_implicit_em_host_snapshot(st)
    @test before.fields.E == E
    success = try
        step!(st)
        true
    catch err
        err isa ArgumentError && occursin("Maxwell residual", err.msg) || rethrow()
        false
    end
    fields = success ? st.fields : st.candidate
    e = oriented(Array(fields.E[3]))
    b = oriented(Array(fields.B[level_axis]))
    residual = maximum(1:3) do i
        maximum(1:3) do j
            l, r = mod1(j - 1, 3), mod1(j + 1, 3)
            diff = (e[i, r] - e[i, l]) + (seed[i, r] - seed[i, l])
            abs(b[i, j] + (-1)^(level_axis - 1) * 4 * diff * factor(0x1p-7))
        end
    end
    @test success == (residual <= 64eps())
    if success
        @test st.latest.faraday <= 64eps()
        saved = cuda_implicit_em_host_snapshot(st)
        @test isequal(cuda_implicit_em_host_snapshot(step!(st; dt = 0)), saved)
        mktempdir() do dir
            path = joinpath(dir, "state")
            save_checkpoint(path, st)
            @test load_checkpoint!(st, path) === st
            @test isequal(cuda_implicit_em_host_snapshot(st), saved)
        end
    else
        @test_throws "Maxwell residual" step!(st)
        @test isequal(cuda_implicit_em_host_snapshot(st), before)
    end
end

@testset "Both Maxwell curls resolve a small signal on another line" begin
    for T in (Float32, Float64), D in (2, 3), i = 1:D, j = 1:D
        i == j || controls(T, D, i, j)
    end
    for level_axis in (1, 2), variable in (false, true)
        plane(level_axis, variable)
    end
end

@testset "A transverse magnetic seed survives subtraction of a large mean" begin
    for (T, level, pulse, h, c) in (
        (Float64, 3.0, 0x1p-55, 0x1p-64, 0x1p40),
        (Float64, 3 * 0x1p40, 0x1p-15, 0x1p-16, 1.0),
        (Float32, 3 * 0x1p56, 0x1p-2, 0x1p-12, 1.0),
    )
        for axis in (1, 2)
            n = (3, 3)
            L = ntuple(d -> T(d == axis ? 3 : 3 * 0x1p64), 2)
            B = ntuple(_ -> zeros(T, n), 3)
            a = axis == 1 ? B[3] : transpose(B[3])
            a[:, 1] .= T(level)
            a[1, 2] = T(pulse)
            st = init!(
                cuda_implicit_empic(
                    n,
                    L,
                    vacuum(T, 2);
                    B = map(device, B),
                    dt = T(h),
                    c = T(c),
                    max_iterations = 2,
                ),
            )
            opening = cuda_implicit_em_host_snapshot(st)
            @test isequal(opening.fields.B, B)
            @test isequal(cuda_implicit_em_host_snapshot(step!(st; dt = 0)), opening)
            # At [2,2] only the weak pulse enters the short-axis derivative.
            saved = cuda_implicit_em_host_snapshot(step!(st))
            k = BigFloat(Array(st.g.k[axis])[2]) / sqrt(BigFloat(3))
            b = axis == 1 ? saved.fields.B[3] : transpose(saved.fields.B[3])
            amplitude = BigFloat(pulse) + BigFloat(b[1, 2]) - BigFloat(b[3, 2])
            target = (-1)^(axis - 1) * BigFloat(h) * BigFloat(c)^2 * k * amplitude / 2
            actual = saved.fields.E[3-axis][2, 2]
            @test abs(target) > 64eps(T)
            @test abs(BigFloat(actual) - target) <= 64eps(T)
            @test actual == T(target)
            @test saved.latest.ampere <= 64eps(T)
            @test isequal(saved, cuda_implicit_em_host_snapshot(step!(st; dt = 0)))
        end
    end
    for T in (Float32, Float64), D = 1:3
        # The first component needs projection. The other two do not,
        # including in D3 since all three components vary only in x.
        n = ntuple(_ -> 3, D)
        B = ntuple(_ -> zeros(T, n), 3)
        for I in CartesianIndices(n)
            B[1][I] = T(I[1] - 2)
            B[2][I] = I[1] == 1 ? T(3) : I[1] == 2 ? T(0x1p-55) : zero(T)
            B[3][I] = -B[2][I]
        end
        st = init!(cuda_implicit_empic(n, T.(n), vacuum(T, D); B = map(device, B), dt = 1))
        a = cuda_implicit_em_host_snapshot(st)
        @test maximum(abs, a.fields.B[1]) <= 64eps(T)
        @test a.fields.B[2:3] == B[2:3]
        @test isequal(a, cuda_implicit_em_host_snapshot(step!(st; dt = 0)))
    end
end

@testset "One Fourier pair on every axis preserves isolated transverse pulses" begin
    # Check the directed interval on the irrational weight with exact squares.
    Q = Rational{BigInt}
    center = Q(0x1.279a74590331cp-1) + Q(0x1.34863e0792bedp-55)
    error = Q(0x1p-107)
    @test 3(center - error)^2 < 1 < 3(center + error)^2
    for (D, transverse) in ((2, true), (3, true), (3, false)), amplitude in (256.0, 2048.0)
        n = ntuple(d -> 3, D)
        L = ntuple(d -> d == 1 ? 3.0 : 3 * 0x1p64, D)
        E = ntuple(d -> zeros(n), 3)
        seed = CartesianIndex(ntuple(d -> d == 2 ? 2 : 1, D))
        # A transverse E3 pulse is constant in z. A single nonzero
        # plane also exercises the initial longitudinal projection.
        for I in CartesianIndices(n)
            if I == seed || (transverse && I[1] == 1 && I[2] == 2)
                E[3][I] = amplitude
            end
        end
        st = init!(
            cuda_implicit_empic(
                n,
                L,
                vacuum(Float64, D);
                E = map(device, E),
                dt = 1,
                c = 0x1p-44,
                max_iterations = 2,
            ),
        )
        before = cuda_implicit_em_host_snapshot(st)
        k = BigFloat(Array(st.g.k[1])[2]) / sqrt(BigFloat(3))
        if transverse
            @test before.fields.E == E
        else
            @test before.fields.E != E
        end
        target = -k * BigFloat(amplitude)
        best = abs(target - BigFloat(Float64(target)))
        if amplitude == 256.0
            @test best < 64eps()
            saved = cuda_implicit_em_host_snapshot(step!(st))
            @test saved.latest.faraday <= 64eps()
            @test saved.fields.E == before.fields.E
            projected = map(a -> BigFloat.(a), before.fields.E)
            wave = map(a -> BigFloat(Array(a)[2]) / sqrt(BigFloat(3)), st.g.k)
            for I in CartesianIndices(n)
                if transverse
                    expected =
                        I[2] != 2 || I[1] == 1 ? 0.0 :
                        I[1] == 2 ? Float64(target) : -Float64(target)
                    @test saved.fields.B[2][I] == expected
                else
                    # The stored field after projection supplies both
                    # terms of Faraday's law on a three-dimensional grid.
                    index(d, off) = CartesianIndex(Base.setindex(Tuple(I), mod1(I[d] + off, 3), d))
                    function deriv(c, d)
                        weight = wave[d]
                        return weight * (projected[c][index(d, 1)] - projected[c][index(d, -1)])
                    end
                    for d = 1:3
                        j, l = mod1(d + 1, 3), mod1(d + 2, 3)
                        value = deriv(j, l) - deriv(l, j)
                        @test abs(BigFloat(saved.fields.B[d][I]) - value) <= 64eps()
                    end
                end
            end
            @test isequal(saved, cuda_implicit_em_host_snapshot(step!(st; dt = 0)))
        else
            @test best > 64eps()
            @test_throws ArgumentError step!(st)
            @test isequal(before, cuda_implicit_em_host_snapshot(st))
        end
    end
end

# The weak line is far below one spacing at the level. A complete
# inverse transform may fail in either the endpoint or the midpoint.
function vacuum_pulse(T, variable, h; budget = 2, tolerance = 64eps(T), substeps = 1)
    E = ntuple(_ -> zeros(T, 3, 3), 3)
    E[3][1, :] .= eps(T) / 16
    E[3][:, 1] .= eps(T) / eps(Float64)
    st = cuda_implicit_empic(
        (3, 3),
        (T(3 * 0x1p-7), T(3 * 0x1p58)),
        vacuum(T, 2);
        E = map(device, E),
        c = T(T === Float32 ? 0x1p-20 : 0x1p-32),
        dt = variable ? 1 : h,
        variable_dt = variable,
        max_iterations = budget,
        nonlinear_atol = tolerance,
        n_sub = substeps,
    )
    return init!(st), E
end

function check_pulse(T, variable, h)
    st, E = vacuum_pulse(T, variable, h)
    first, _ = vacuum_pulse(T, variable, h; budget = 1)
    before = cuda_implicit_em_host_snapshot(first)
    direct = try
        step!(first; dt = h)
        true
    catch err
        err isa ArgumentError &&
            (occursin("category 8", err.msg) || occursin("Maxwell residual", err.msg)) ||
            rethrow()
        @test isequal(cuda_implicit_em_host_snapshot(first), before)
        false
    end
    step!(st; dt = h)
    saved = cuda_implicit_em_host_snapshot(st)
    @test saved.latest.iterations == (direct ? 1 : 2)
    @test direct
    @test saved.schema === 7 && saved.vacuum_solver === :line_curls
    if direct
        @test isequal(saved.fields, cuda_implicit_em_host_snapshot(first).fields)
        @test isequal(st.latest, first.latest)
    end
    r = saved.latest
    @test max(r.ampere, r.faraday, r.velocity) <= 64eps(T)
    @test max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps(T)
    @test all(iszero, r.work[1:4])
    @test isfinite(r.work[5])
    # A real-space derivative at the average of the two stored
    # endpoints independently tests all three active Maxwell rows.
    a = Float64.(E[3])
    e = Float64.(saved.fields.E[3])
    bx, by = map(x -> Float64.(x), saved.fields.B[1:2])
    dx(f) = factor(0x1p-7) .* (circshift(f, (-1, 0)) .- circshift(f, (1, 0)))
    dy(f) = factor(0x1p58) .* (circshift(f, (0, -1)) .- circshift(f, (0, 1)))
    c = Float64(st.configuration.c)
    @test maximum(abs, bx .+ (h / 2) .* (dy(a) .+ dy(e))) <= 64eps(T)
    @test maximum(abs, by .- (h / 2) .* (dx(a) .+ dx(e))) <= 64eps(T)
    @test maximum(abs, (e .- a) .- (h * c^2 / 2) .* (dx(by) .- dy(bx))) <= 64eps(T)
    @test maximum(abs, dx(bx) .+ dy(by)) <= 256eps(T)
    @test abs(by[2, 2]) > 0
    @test isequal(cuda_implicit_em_host_snapshot(step!(st; dt = 0)), saved)

    h == 2 || return
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 17)
        continued = cuda_implicit_em_host_snapshot(step!(st; dt = h))
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            target, _ = vacuum_pulse(T, variable, h)
            @test restore!(target, path) === target
            @test isequal(cuda_implicit_em_host_snapshot(target), saved)
            @test isequal(cuda_implicit_em_host_snapshot(step!(target; dt = h)), continued)
        end
    end
end

@testset "Independent vacuum proposal retains both Maxwell limits and replay" begin
    for T in (Float32, Float64), variable in (false, true), h in (1, 2)
        check_pulse(T, variable, h)
    end
    # A steep field on the short axis needs the coupled inverse.
    # Keep the single-iteration budget even on a very long box.
    for T in (Float32, Float64)
        E = ntuple(_ -> zeros(T, 3, 3), 3)
        E[3] .= 1
        E[3][1, :] .= 2
        c = T(T === Float32 ? 0x1p-8 : 0x1p-15)
        st = init!(
            cuda_implicit_empic(
                (3, 3),
                (T(3), T(3 * 0x1p65)),
                vacuum(T, 2);
                dt = 1,
                c,
                E = map(device, E),
                max_iterations = 1,
            ),
        )
        f = cuda_implicit_em_host_snapshot(step!(st))
        @test f.latest.iterations == 1
        @test max(f.latest.ampere, f.latest.faraday) <= 64eps(T)
        k = 2pi / 3
        gain = inv(1 + (k * Float64(c) / 2)^2)
        corrected = 4 / 3 + (2gain - 1) * (2 / 3)
        @test abs(f.fields.E[3][1, 1] - corrected) <= 4eps(T)
        @test abs(f.fields.B[2][2, 1] + factor(1.0) * gain) <= 4eps(T)
        @test isequal(cuda_implicit_em_host_snapshot(step!(st; dt = 0)), f)
    end
    # Invalid device residuals must fail before any retry can replace them.
    st, _ = vacuum_pulse(Float64, false, 2)
    X._ces_scope(st) do
        for i = 4:9, bad in (NaN, Inf), retry in (false, true)
            data = zeros(Int64, length(st.status))
            data[i] = reinterpret(Int64, bad)
            copyto!(st.status, data)
            @test_throws "nonfinite" X._cpem_constraints(st; trial = true, retry)
        end
        fill!(st.status, 0)
    end
    # A second proposal still has to pass the original absolute bounds.
    for T in (Float32, Float64)
        st, _ = vacuum_pulse(T, false, 2; tolerance = zero(T))
        before = cuda_implicit_em_host_snapshot(st)
        @test_throws ArgumentError step!(st)
        @test isequal(cuda_implicit_em_host_snapshot(st), before)
    end
end

end
