include("common.jl")
const Q = Rational{BigInt}
qsum(a) = sum(Q, a)
const snap = cuda_hybrid_host_snapshot
const diagnose = cuda_hybrid_host_diagnostics
# NGP particles at grid nodes, repeated only for compatible-size restart sinks.
function lattice(T, n::NTuple{D}, copies = 1) where {D}
    p = ParticleSet{D,T}(prod(n) * copies)
    p.id .= eachindex(p.id)
    for (i, I) in enumerate(CartesianIndices(n)), l = 1:copies
        j = i + (l - 1) * prod(n)
        for d = 1:D
            p.x[d][j] = I[d] - 1
        end
        p.weight[j] = inv(T(copies))
    end
    p
end
# Independent spatial reference. Sum the sine series line by line in 192 bits.
function matrix(N)
    setprecision(192) do
        Float64[
            -4 * big(π) / N^2 *
            sum(k -> k * sinpi(2big(k) * (i - j) / N), 1:((N-1)÷2); init = big(0.0)) for i = 1:N,
            j = 1:N
        ]
    end
end
function deriv(A, d)
    n = size(A)
    d > length(n) && return zeros(n)
    M = matrix(n[d])
    map(CartesianIndices(A)) do I
        sum(j -> M[I[d], j] * Float64(A[Base.setindex(I, j, d)]), 1:n[d])
    end
end
nextaxis(i) = mod1(i + 1, 3)
prevaxis(i) = mod1(i + 2, 3)
curl(B) = ntuple(i -> deriv(B[prevaxis(i)], nextaxis(i)) - deriv(B[nextaxis(i)], prevaxis(i)), 3)
function audit_cgl(st)
    s = snap(st)
    T = typeof(s.time)
    f = s.fields
    N = length(f.n)
    n = Float64.(f.n)
    b = map(a -> Float64.(a), f.B)
    u = map(a -> Float64.(a), f.ui)
    p = Float64.(f.pe)
    r = Float64.(s.gyrotropic.fields.parallel)
    norm2 = sum(a -> a .^ 2, b)
    a = 3 / 8
    c = 1 / 16
    @test maxabs(p - a .* n .* sqrt.(norm2)) <= 8eps(T)
    @test maxabs(r - c .* n .^ 3 ./ norm2) <= 8eps(T)
    # Form the complete represented pressure tensor before differentiating.
    P(i, j) = (i == j ? p : zeros(size(n))) + (r - p) .* b[i] .* b[j] ./ norm2
    grad = ntuple(i -> sum(j -> deriv(P(i, j), j), 1:ndims(n)), 3)
    current = curl(b)
    e = ntuple(3) do i
        j = nextaxis(i)
        k = prevaxis(i)
        (current[j] .* b[k] - current[k] .* b[j] - grad[i]) ./ n - u[j] .* b[k] + u[k] .* b[j]
    end
    forceerr = maxdiff(f.gradp, grad)
    currenterr = maxdiff(f.J, current)
    eerr = maxdiff(f.E, e)
    @test forceerr < 32eps(T)
    @test currenterr < 32eps(T)
    @test eerr < 64eps(T)
    @test maxabs(sum(d -> deriv(b[d], d), 1:ndims(n))) <= 64eps(T)
    diag = diagnose(st)
    @test diag.divergence_max <= 64eps(T)
    @test diag.represented_electron_internal_exact == qsum(p) + qsum(r) / 2
    @test diag.cgl_invariants.parallel_max_defect_exact <= 8eps(T)
    @test diag.cgl_invariants.perpendicular_max_defect_exact <= 8eps(T)
    kinetic = sum(v -> sum(abs2, Float64.(v)), only(s.species).v) / 2
    magnetic = sum(norm2) / 2
    energy = kinetic + magnetic + sum(p) + sum(r) / 2
    @test abs(diag.energy.total - energy) <= N * 8eps(T)
    (; energy, forceerr, currenterr, eerr)
end
maxabs(a) = maximum(abs, a)
maxdiff(A, B) = maximum(map((a, b) -> maxabs(a .- b), A, B))
function restart(st, make)
    mktempdir() do dir
        raw = joinpath(dir, "raw")
        arc = joinpath(dir, "arc")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 233)
        before = snap(st)
        expected = snap(step!(st))
        changed = deepcopy(before)
        changed.fields.E[1][1] += one(eltype(changed.fields.E[1]))
        serialize(joinpath(dir, "bad"), changed)
        target = make(2)
        for (read!, file) in ((load_checkpoint!, raw), (load_archive!, arc))
            prior = snap(target)
            @test_throws ArgumentError load_checkpoint!(target, joinpath(dir, "bad"))
            @test isequal(snap(target), prior)
            @test read!(target, file) === target
            @test isequal(snap(target), before)
            @test isequal(snap(step!(target)), expected)
        end
    end
end
# Helical mode in the last active direction. For signed k, b=By+iBz in the cyclic
# frame has J=-k b. With u'=ik A b and b'=ik(u+k A b), λ²=k² A (λ+1).
function wave(T, D, h, sign)
    n = ntuple(i -> i == D ? 11 : i + 1, D)
    k = -2π / 11
    amplitude = 1 / 16
    magnitude = hypot(1.0, amplitude)
    A = 1 - ((1 / 16) / magnitude^2 - (3 / 8) * magnitude) / magnitude^2
    b0 = [amplitude * cis(k * (I[D] - 1)) for I in CartesianIndices(n)]
    β = k^2 * A
    λ = (β + sign * sqrt(β^2 + 4β)) / 2
    ratio = k * A / λ
    i, j, l = D, nextaxis(D), prevaxis(D)
    B = ntuple(_ -> zeros(T, n), 3)
    B[i] .= 1
    B[j] .= real.(b0)
    B[l] .= imag.(b0)
    function make(copies)
        p = lattice(T, n, copies)
        p.v[j] .= ratio .* repeat(vec(real.(b0)), copies)
        p.v[l] .= ratio .* repeat(vec(imag.(b0)), copies)
        law = CGLElectrons(T(3 / 8), T(1 / 16), one(T), one(T))
        st = cuda_hybrid_stepper(
            n,
            T.(n),
            HybridModel(law),
            to_gpu(p);
            B = map(gpu, B),
            shape = NGP(),
            dt = T(h),
            NB = 2,
        )
        init!(st)
    end
    st = make(1)
    first = audit_cgl(st)
    for z = 1:Int(1 / h)
        step!(st)
    end
    r = snap(st)
    final = audit_cgl(st)
    b = complex.(Float64.(r.fields.B[j]), Float64.(r.fields.B[l]))
    v = only(r.species).v
    u = reshape(complex.(Float64.(v[j]), Float64.(v[l])), n)
    b_err = maxabs(b - b0 * cis(λ)) / amplitude
    u_err = maxabs(u - ratio * b0 * cis(λ * (1 - h / 2))) / (amplitude * abs(ratio))
    w_err = abs(angle(sum(b .* conj.(b0))) - λ)
    drift = abs(final.energy - first.energy) / (prod(n) * amplitude^2)
    @test r.time == one(T)
    @test r.velocity_offset == -h / 2
    @test all(isone, r.fields.n)
    @test drift < 0.25h^2 + 24eps(T) / amplitude^2
    println((; case = :cgl, T, n, sign, h, b_err, u_err, w_err, drift, final))
    flush(stdout)
    if h == 1 / 32 && sign > 0
        restart(st, make)
    end
    (; b_err, u_err, w_err, drift)
end
# No axial field. A circular, force-free mode sampled at k=π/2 gives J=-kB.
# Alternate signs across every two-node direction. The first derivative kills
# each transverse Nyquist plane while the full Laplacian includes every one.
function resistive(T, D, h)
    k = π / 2
    n = ntuple(d -> d == D ? 4 : 2, D)
    e, eh = 1 / 2, 1 / 32
    λ = k^2 * (e + eh * (k^2 + (D - 1) * π^2))
    p = lattice(T, n)
    B = ntuple(_ -> zeros(T, n), 3)
    for I in CartesianIndices(n)
        alt = prod(d -> iseven(I[d]) ? -1 : 1, 1:D-1; init = 1)
        B[nextaxis(D)][I] = alt * cospi((I[D] - 1) / 2) / 16
        B[prevaxis(D)][I] = alt * sinpi((I[D] - 1) / 2) / 16
    end
    law = HybridModel(IsothermalElectrons(zero(T)); η = T(e), ηH = T(eh))
    st = init!(cuda_hybrid_stepper(n, T.(n), law, to_gpu(p); dt = T(h), B = map(gpu, B)))
    before = snap(st)
    @test_throws ArgumentError step!(st; dt = T(3))
    @test isequal(snap(st), before)
    amp0 = diagnose(st).energy.magnetic
    old = amp0
    for z = 1:Int(1 / h)
        step!(st)
        r = snap(st)
        @test all(a -> all(iszero, a), only(r.species).v)
        @test maxdiff(r.fields.J, map(a -> -k .* a, r.fields.B)) < 16eps(T)
        @test maxdiff(r.fields.E, map(a -> -(λ / k) .* a, r.fields.B)) < 16eps(T)
        d = diagnose(st)
        @test d.energy.magnetic < old
        @test d.divergence_max == 0
        old = d.energy.magnetic
    end
    f = snap(st).fields
    amp = sum(a -> sum(abs2, Float64.(a)), f.B)
    value = sqrt(amp / (2amp0))
    poly = sum(j -> (-λ * h)^j / factorial(j), 0:4)^(Int(1 / h))
    error = abs(value - exp(-λ))
    @test abs(value - poly) < 16eps(T)
    println((; case = :diffusion, T, n, λ, h, error, value, poly, energy_ratio = old / amp0))
    flush(stdout)
    error
end
@testset "Independent CUDA P13/P14 physics" begin
    @testset "Mixed Nyquist diffusion $D $T" for T in (Float32, Float64), D = 1:3
        errors = map(h -> resistive(T, D, h), (1 / 2, 1 / 4, 1 / 8))
        orders = log2.(errors[1:2] ./ errors[2:3])
        println((; case = :decayorders, D, T, orders))
        @test all(>(3.8), orders)
    end
    @testset "Signed waves $D $T $s" for T in (Float32, Float64), D = 1:3, s in (-1, 1)
        rows = map(h -> wave(T, D, h, s), (1 / 8, 1 / 16, 1 / 32))
        for key in (:b_err, :u_err)
            e = map(r -> getproperty(r, key), rows)
            orders = log2.(e[1:2] ./ e[2:3])
            println((; case = :orders, D, T, s, key, orders))
            @test all(o -> 1.8 < o < 2.2, orders)
            @test last(e) < 1e-3
        end
        @test last(rows).w_err < 1e-3
        @test last(rows).drift < 0.001
        flush(stdout)
    end
end
