using HybridPlasmaPIC, Test
using Serialization: serialize
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)

const cu = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
resident(a::Array{T,D}) where {D,T} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
resident(ps::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(resident, ps.x),
    map(resident, ps.v),
    resident(ps.weight),
    resident(ps.id),
    resident(ps.tag),
    ps.q,
    ps.m,
)

function ions(T, n::NTuple{D}, dx, count = prod(n)) where {D}
    ps = ParticleSet{D,T}(count; m = T(1024))
    for i = 1:count
        I = CartesianIndices(n)[i]
        for d = 1:D
            ps.x[d][i] = T(I[d] - 1) * dx[d]
        end
        ps.weight[i] = T(prod(dx))
    end
    return resident(ps)
end

# Enumerate the 2^D choices of a one-sided gradient at every vertex.
# Project each with the local tensor and distribute its variational
# derivative back to all nodes of that simplex. No face averaging or
# complex buffers are shared with the device calculation.
function reference(p::Array{T,D}, n, B, dx, k, r) where {T,D}
    grid = CartesianIndices(p)
    temp = Float64.(p) ./ n
    rate = zeros(size(p))
    loss = 0.0
    for I in grid
        b = [Float64(a[I]) for a in B]
        norm2 = sum(abs2, b)
        for signs in Iterators.product(ntuple(_ -> (-1, 1), D)...)
            neighbors = ntuple(D) do d
                CartesianIndex(ntuple(j -> j == d ? mod1(I[j] + signs[d], size(p, j)) : I[j], D))
            end
            slope = [signs[d] * (temp[neighbors[d]] - temp[I]) / dx[d] for d = 1:D]
            along = sum(slope[d] * b[d] for d = 1:D)
            for d = 1:D
                flux = r * slope[d] + (k == r ? 0.0 : (k - r) * b[d] * along / norm2)
                loss += slope[d] * flux / (1 << D)
                a = signs[d] * flux / (dx[d] * (1 << D))
                rate[I] += a
                rate[neighbors[d]] -= a
            end
        end
    end
    return rate, loss
end

function heating(st, p, n, B)
    return cu._ch_scope(st) do
        rate = st.work.adiabatic.rates[1]
        active = cu._cx_heat!(st, rate, resident(p), resident(n), map(resident, B))
        @test active
        Array(rate)
    end
end

@testset "One-sided gradient ensembles $T $n $shape" for (T, n, shape) in (
    (Float64, (7,), CIC()),
    (Float32, (6,), PCS()),
    (Float32, (5, 2), NGP()),
    (Float64, (4, 5), TSC()),
    (Float32, (4, 3, 5), CIC()),
    (Float64, (3, 4, 2), PCS()),
)
    D = length(n)
    dx = ntuple(d -> T((d + 1) / 2), D)
    L = dx .* n
    p = reshape(T[1 + mod(3i, 11) / 16 for i = 1:prod(n)], n)
    density = reshape(T[1 + mod(i, 5) / 8 for i = 1:prod(n)], n)
    directions = ntuple(d -> reshape(T[(mod(i * d + d^2, 9) - 3.5) / 4 for i = 1:prod(n)], n), 3)
    # The local tensor is tested below on fully varying directions.
    # For plasma evolution each component must be transverse to its variation.
    guide = ntuple(3) do d
        axis = mod1(d + 1, D)
        [T(axis == d ? 0.5 : (mod(I[axis] * d + d^2, 9) - 3.5) / 8) for I in CartesianIndices(n)]
    end
    zeroB = ntuple(_ -> zeros(T, n), 3)
    dt = T(1 / 64)
    for (k, r) in ((0.125, 0.125), (0.125, 0.0), (0.0, 0.125))
        B = k == r ? zeroB : directions
        c =
            k == r ? ConductingElectrons(T(2); κ = T(k)) :
            FieldAlignedConductingElectrons(T(2); κ_parallel = T(k), κ_perpendicular = T(r))
        make(count = prod(n); field = k == r ? zeroB : guide, operator = :paired_faces) =
            cuda_hybrid_stepper(
                n,
                L,
                HybridModel(c),
                ions(T, n, dx, count);
                dt,
                shape,
                B = map(resident, field),
                pe = resident(p),
                heat_operator = operator,
                NB = 2,
            )
        if k != r
            @test_throws "nonzero magnetic direction" make(; field = zeroB)
        end
        st = init!(make())
        s0 = cuda_hybrid_host_snapshot(st)
        @test s0.schema == (k == r ? 15 : 16)
        rate = heating(st, p, density, B)
        exact, loss = reference(p, density, B, dx, k, r)
        @test maximum(abs, rate - exact) <= 8eps(T) * max(1, maximum(abs, exact))
        @test abs(sum(Float64, rate)) <= 8eps(T) * sum(abs, exact)
        @test loss > 0
        @test isapprox(sum(rate .* (Float64.(p) ./ density)), -loss; rtol = 64eps(T))
        @test all(iszero, heating(st, 2 .* density, density, B))
        if k != r
            @test_throws "Cartesian paired heat" heating(st, p, density, zeroB)
            @test heating(st, p, density, B) == rate
        end
        @test isequal(cuda_hybrid_host_snapshot(st), s0)
        for h in (dt, dt / 2)
            @test step!(st; dt = h) === st
        end
        s = cuda_hybrid_host_snapshot(st)
        @test s.fields.pe != p && minimum(s.fields.pe) > 0
        @test s.step == 2 && s.last_dt == dt / 2
        mktempdir() do dir
            raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
            save_checkpoint(raw, st)
            archive_run(archive, st; rng_seed = 0)
            resumed = cuda_hybrid_host_snapshot(step!(st))
            for (read!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
                fresh = make(1)
                read!(fresh, path)
                @test isequal(cuda_hybrid_host_snapshot(fresh), s)
                next = cuda_hybrid_host_snapshot(step!(fresh))
                @test next.fields.pe ≈ resumed.fields.pe atol = 32eps(T) rtol = 0
                @test all(
                    map(
                        (a, b) -> maximum(abs, a - b) <= 32eps(T),
                        only(next.species).v,
                        only(resumed.species).v,
                    ),
                )
            end
            @test_throws ArgumentError load_checkpoint!(make(; operator = :spectral), raw)
            bad = deepcopy(s)
            bad.opening.pe[1] += T(1 / 16)
            serialize(raw, bad)
            @test_throws ArgumentError load_checkpoint!(st, raw)
            @test isequal(cuda_hybrid_host_snapshot(st), resumed)
        end
    end
end

# At the origin the two sine profiles have zero curvature. Their
# mixed derivatives also vanish. The cosine sees Kxx = 2 and a
# second difference of -2. Dropping the x term from either cross
# product halves the rate after the neighboring fluxes are averaged.
@testset "Perpendicular conduction at a symmetry point $T" for T in (Float32, Float64)
    n = (4, 4, 4)
    dx = (ldexp(one(T), 60), one(T), one(T))
    B = ntuple(_ -> ones(T, n), 3)
    p = T[
        4 + cospi((i - 1) / 2) + sinpi((j - 1) / 2) - sinpi((k - 1) / 2) for i = 1:4, j = 1:4,
        k = 1:4
    ]
    law = FieldAlignedConductingElectrons{T}(2; κ_parallel = 0, κ_perpendicular = 3)
    st = init!(
        cuda_hybrid_stepper(
            n,
            dx .* n,
            HybridModel(law),
            ions(T, n, dx);
            dt = T(1 / 64),
            shape = NGP(),
            B = map(resident, B),
            pe = resident(p),
            heat_operator = :paired_faces,
        ),
    )
    rate = heating(st, p, ones(T, n), B)
    @test rate[1] ≈ -T(4) / dx[1]^2 rtol = 8eps(T) atol = 0
    @test iszero(sum(Float64, rate))
    saved = cuda_hybrid_host_snapshot(st)
    @test saved.policy === 3
    # Replaying the preceding policy must still use the two rounded
    # determinants. Their first-stage rate is half the resolved rate.
    policy = T === Float32 ? 1 : 2
    cu._ch_scope(st) do
        a, f = st.work.adiabatic.rates[1], st.fields
        @test cu._cx_heat!(st, a, f.pe, f.n, f.B, st.dt, policy)
        @test first(Array(a)) == -T(2) / dx[1]^2
    end
    mktempdir() do dir
        path = joinpath(dir, "opening")
        old = (; saved..., policy)
        serialize(path, old)
        load_checkpoint!(st, path)
        @test isequal(old, cuda_hybrid_host_snapshot(step!(st; dt = zero(T))))
        @test cuda_hybrid_host_snapshot(init!(st)).policy === 3
    end
end

# Even when the dot product or the double cross product is accurate,
# its contribution can cancel the weak isotropic term.
# At the central node the x gradients in the adjacent cells are
# (1,v,±1/dz). On this plane B = (1,1,1) and Kxx + v*Kxy = 0.
# The forward and backward x-face fluxes are therefore ±Kxz/(2dz).
# The y slopes are constant. At the z neighbors the transverse
# fields (-v,±1) give the same dot product -v and equal norms.
@testset "Competing parallel and transverse heat $T" for T in (Float32, Float64)
    n = (5, 5, 4)
    dx = (one(T), one(T), ldexp(one(T), 60))
    for (k, r, v) in ((3, 1, -2.5), (1, 2, 5.0))
        B = ntuple(3) do d
            T[(iseven(z) ? 1 : (-v, 2 - z, 1)[d]) for x = -2:2, y = -2:2, z = 0:3]
        end
        p = T[16 + x + v * y + x * sinpi(z / 2) for x = -2:2, y = -2:2, z = 0:3]
        law = FieldAlignedConductingElectrons{T}(2; κ_parallel = k, κ_perpendicular = r)
        function make(count = prod(n))
            ps = ions(T, n, dx, count)
            foreach(a -> fill!(a, T(1 / 4)), ps.v)
            return cuda_hybrid_stepper(
                n,
                dx .* n,
                HybridModel(law),
                ps;
                dt = T(1 / 64),
                shape = NGP(),
                B = map(resident, B),
                pe = resident(p),
                heat_operator = :paired_faces,
            )
        end
        st = init!(make())
        rate = heating(st, p, ones(T, n), B)
        expected = T(k - r) / 3 / dx[3]
        @test rate[3, 3, 1] ≈ expected rtol = 8eps(T) atol = 0
        @test abs(sum(Float64, rate)) <= 8eps(T) * sum(abs, rate)
        @test sum(rate .* p) < 0
        policy = k < r ? 3 : T === Float32 ? 1 : 2
        cu._ch_scope(st) do
            a, f = st.work.adiabatic.rates[1], st.fields
            @test cu._cx_heat!(st, a, f.pe, f.n, f.B, st.dt, policy)
            @test iszero(Array(a)[3, 3, 1])
        end
        initial = cuda_hybrid_host_snapshot(st)
        @test initial.policy === 4
        mktempdir() do dir
            path = joinpath(dir, "raw")
            old = (; initial..., policy)
            serialize(path, old)
            load_checkpoint!(st, path)
            @test isequal(cuda_hybrid_host_snapshot(step!(st; dt = 0)), old)
            @test_throws "strict RK4 diffusion bound" step!(st; dt = T(1 / 4))
            @test isequal(cuda_hybrid_host_snapshot(st), old)
            saved = cuda_hybrid_host_snapshot(step!(st))
            @test saved.policy === 4
            @test minimum(saved.fields.pe) > 0
            save_checkpoint(path, st)
            fresh = make(1)
            load_checkpoint!(fresh, path)
            @test isequal(cuda_hybrid_host_snapshot(fresh), saved)
            step!(st; dt = T(1 / 128))
            step!(fresh; dt = T(1 / 128))
            @test isequal(cuda_hybrid_host_snapshot(fresh), cuda_hybrid_host_snapshot(st))
        end
    end
end

@testset "Paired differences at the temperature rounding floor $T" for T in (Float32, Float64)
    p = T[1, 1+eps(T)]
    n = T[1+eps(T), 1+2eps(T)]
    @test p[1] / n[1] == p[2] / n[2]
    Q = Rational{BigInt}
    expected = T((Q(p[2]) / Q(n[2]) - Q(p[1]) / Q(n[1])) / 4)
    @test expected > 0
    model = HybridModel(ConductingElectrons(T(2); κ = T(1 / 8)))
    st = init!(
        cuda_hybrid_stepper(
            (2,),
            (T(2),),
            model,
            ions(T, (2,), (one(T),));
            dt = T(1 / 32),
            pe = resident(p),
            shape = NGP(),
            heat_operator = :paired_faces,
        ),
    )
    @test heating(st, p, n, ntuple(_ -> zeros(T, 2), 3)) ≈ T[expected, -expected] rtol = 8eps(T) atol =
        0
    s = cuda_hybrid_host_snapshot(st)
    @test_throws "strict RK4 diffusion bound" step!(st; dt = T(6))
    @test isequal(cuda_hybrid_host_snapshot(st), s)
    @test step!(st) === st
end

function two_cell_heat(operator, p, n, dt)
    ps = ions(Float64, (2,), (1.0,))
    copyto!(ps.weight, n)
    model = HybridModel(ConductingElectrons(2.0; κ = 0.125); nfloor = minimum(n) / 2)
    return init!(
        cuda_hybrid_stepper(
            (2,),
            (2.0,),
            model,
            ps;
            dt,
            shape = NGP(),
            pe = resident(p),
            heat_operator = operator,
        ),
    )
end

@testset "Tiny normal temperature products, $operator" for operator in (:paired_faces, :spectral)
    # The two rounded quotients coincide. Before cancellation, each cross
    # product is normal but their exact difference is only 2^-1104.
    scale = 0x1.0p-500
    p = [scale, nextfloat(scale)]
    n = [nextfloat(scale), nextfloat(scale, 2)]
    Q = Rational{BigInt}
    delta = Float64(Q(p[2]) / Q(n[2]) - Q(p[1]) / Q(n[1]))
    # With two unit cells the alternating mode sees the second difference
    # or the full Fourier Nyquist symbol. Its amplitude is delta/2.
    rate = delta * (operator === :paired_faces ? 4 : pi^2) / 16
    expected = [rate, -rate]
    st = two_cell_heat(operator, p, n, scale / 32)
    B = ntuple(_ -> zeros(2), 3)
    @test_throws ArgumentError heating(st, p .* 0x1.0p-24, n, B)
    for s in (0x1.0p-11, 1.0, 0x1.0p15)
        @test heating(st, s .* p, s .* n, B) ≈ expected rtol = 8eps(Float64) atol = 0
    end
    @test heating(st, reverse(p), reverse(n), B) ≈ -expected rtol = 8eps(Float64) atol = 0
    @test step!(st) === st
    @test Array(st.work.adiabatic.rates[1]) ≈ expected rtol = 8eps(Float64) atol = 0
end

@testset "Temperature product interval replay, $operator" for operator in (:paired_faces, :spectral)
    # The pressure at the first node drops one representable value. The
    # earlier law lost 3x² scale² and stored zero rates at all four stages.
    scale = 0x1.0p-511
    x = 1.25 * 0x1.0p-28
    p = scale .* [1.0, 1 + 3x]
    n = scale .* [1 - x, 1 + 2x]
    dt = scale * (operator === :paired_faces ? 5 : 2)
    st = two_cell_heat(operator, p, n, dt)
    saved = cuda_hybrid_host_snapshot(step!(st))
    @test saved.policy === 2
    @test saved.fields.pe == [prevfloat(scale), p[2]]
    relabelled = (; saved..., policy = 1)
    mktempdir() do dir
        path = joinpath(dir, "history")
        serialize(path, relabelled)
        @test_throws "pressure replay" load_checkpoint!(st, path)
        @test isequal(saved, cuda_hybrid_host_snapshot(st))
        old = (; relabelled..., fields = (; saved.fields..., pe = p))
        serialize(path, old)
        load_checkpoint!(st, path)
        @test isequal(old, cuda_hybrid_host_snapshot(st))
        @test step!(st; dt = 0) === st
        @test_throws "strict RK4 diffusion bound" step!(st; dt = 10dt)
        archive = joinpath(dir, "resaved")
        archive_run(archive, st; rng_seed = 0)
        fresh = two_cell_heat(operator, p, n, dt)
        load_archive!(fresh, archive)
        @test isequal(old, cuda_hybrid_host_snapshot(fresh))
        next = cuda_hybrid_host_snapshot(step!(fresh))
        @test next.policy === 2
        @test next.fields.pe == saved.fields.pe
    end
end

@testset "Face heat requires constant conduction" begin
    T = Float64
    for c in (
        EvolvingElectrons(2.0),
        IsothermalElectrons(1.0),
        FluxLimitedConductingElectrons{Float64}(
            2.0;
            kappa = 0.125,
            conductivity = :constant,
            reference_temperature = 1.0,
            electron_mass = 0.5,
            alpha = 0.125,
        ),
    )
        @test_throws "constant conductivity" cuda_hybrid_stepper(
            (2,),
            (2.0,),
            HybridModel(c),
            ions(T, (2,), (1.0,));
            dt = 1 / 32,
            heat_operator = :paired_faces,
        )
    end
end
