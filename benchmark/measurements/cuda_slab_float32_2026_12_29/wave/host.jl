# Host arithmetic audit of selected P15 formulas, not a device/backend test.
using HybridPlasmaPIC, Random
const ROOT = realpath(pwd())
@assert realpath(pkgdir(HybridPlasmaPIC)) == ROOT
@assert VERSION == v"1.13.6" && Threads.nthreads() == 1
println((;
    version = VERSION,
    threads = Threads.nthreads(),
    source = ROOT,
    openblas = ENV["OPENBLAS_NUM_THREADS"],
))
const _CH = HybridPlasmaPIC
const BM = joinpath(ROOT, "benchmark", "cuda_mpi_electrostatic")
include(joinpath(BM, "reference.jl"))
include(joinpath(BM, "checks.jl"))
module HostRN
const add_rn = +
const sub_rn = -
const mul_rn = *
const div_rn = /
const fma_rn = fma
@inline function atomic_add!(ptr, term)
    val = unsafe_load(ptr)
    unsafe_store!(ptr, val + term)
    val
end
@inline function atomic_cas!(ptr, old, term)
    val = unsafe_load(ptr)
    reinterpret(UInt32, val) == reinterpret(UInt32, old) && unsafe_store!(ptr, term)
    val
end
end
const INDEX = Ref(0)
_ch_index() = INDEX[]
_ch_flag!(status, category, i, part) = error("admission: category=$category index=$i part=$part")
function code(relpath, ranges...)
    path = joinpath(ROOT, "ext", relpath)
    lines = readlines(path)
    for r in ranges
        src = replace(join(lines[r], "\n"), "CUDA." => "HostRN.")
        Base.include_string(@__MODULE__, src, path * "[" * string(r) * "]")
    end
end
code("cuda_hybrid/validation.jl", 7:10)
code("cuda_hybrid/cartesian_kernels.jl", 3:5)
code("cuda_hybrid/kernels.jl", 1:22, 74:101)
code("cuda_yee_em/kernels.jl", 11:40, 56:57, 77:85, 176:185)
code("cuda_yee_em/float32.jl", 103:106)
code("cuda_electrostatic/cartesian.jl", 62:70)
code("cuda_mpi_electrostatic/evolution.jl", 83:85, 92:106)
code("cuda_mpi_electrostatic/kernels.jl", :)
code("cuda_mpi_electrostatic/arbitrary.jl", 1:294, 366:390)
code("cuda_mpi_electrostatic/rebalance.jl", 26:87)
code("cuda_mpi_electrostatic/repartition.jl", 1:14, 62:74)
function launch(f, n, args...)
    GC.@preserve args begin
        for i = 1:n
            INDEX[] = i
            f(nothing, args..., n)
        end
    end
end

function groups(layout)
    [_dcp_layout_bounds(layout, j - 1) for j in eachindex(layout)]
end
function bins(T, rows, layout, dx)
    out = [Int[] for j in eachindex(layout)]
    for (i, p) in enumerate(rows)
        c = 1 + floor(Int, Float64(T(p.x)) / Float64(dx))
        who = _dcp_layout_owner(layout, c)
        push!(out[who+1], i)
    end
    out
end
species_range = 1:2
function particles(T, rows, indices, s)
    which = [i for i in indices if rows[i].s == s]
    x = T[rows[i].x for i in which]
    w = T[rows[i].w for i in which]
    (; which, x, w)
end
function host_field(T, shape, rows, layout; L = T(LENGTH), bg = T(BACKGROUND))
    n = last(layout)
    dx = L / T(n)
    _dcp_check_layout(layout, n, length(layout), shape isa CIC ? 1 : 2)
    axis = groups(layout)
    lists = bins(T, rows, layout, dx)
    P = length(layout)
    scratch = [zeros(T, hi - lo + 1 + (shape isa CIC ? 1 : 3)) for (lo, hi) in axis]
    for (r, (lo, hi)) in enumerate(axis), s in species_range
        ps = particles(T, rows, lists[r], s)
        launch(
            _dcp_charge!,
            length(ps.x),
            scratch[r],
            ps.x,
            ps.w,
            T(CHARGES[s]),
            L,
            dx,
            n,
            lo,
            hi,
            shape,
        )
    end
    rho = [zeros(T, hi - lo + 1) for (lo, hi) in axis]
    ratios = similar.(rho)
    Ex = similar.(rho)
    for r in eachindex(layout)
        left = scratch[mod1(r - 1, P)]
        right = scratch[mod1(r + 1, P)]
        m = length(rho[r])
        if shape isa CIC
            launch(_dcp_close_charge!, m, rho[r], scratch[r], left[end], bg)
        else
            launch(
                _dcp_close_tsc_charge!,
                m,
                rho[r],
                scratch[r],
                (left[end-1], left[end]),
                right[1],
                bg,
            )
        end
        launch(_dcp_scaled_sum_input!, m, ratios[r], rho[r], n)
    end
    mean = sum(sum, ratios)
    for r in eachindex(layout)
        m = length(rho[r])
        launch(_dcp_gauss_increment!, m, ratios[r], rho[r], mean, dx)
        accumulate!(+, Ex[r], ratios[r])
    end
    tails = last.(Ex)
    tail = sum(tails)
    offset = zero(T)
    for (r, (lo, hi)) in enumerate(axis)
        m = length(rho[r])
        launch(_dcp_close_prefix!, m, Ex[r], lo, n, offset, tail)
        launch(_dcp_scaled_sum_input!, m, ratios[r], Ex[r], n)
        offset += tails[r]
    end
    mean = sum(sum, ratios)
    for r in eachindex(layout)
        launch(_dcp_field_mean!, length(Ex[r]), Ex[r], mean)
    end
    (; rho = vcat(rho...), Ex = vcat(Ex...))
end
function residual(mesh)
    rho = Float64.(mesh.rho)
    field = Float64.(mesh.Ex)
    maximum(
        abs,
        (field .- circshift(field, 1)) ./ (LENGTH / length(rho)) .- rho .+ sum(rho) / length(rho),
    )
end
function shifted(rows, ids, T, c)
    T[rows[i].v[c] for i in ids]
end
function advance(
    T,
    shape,
    rows,
    layout,
    mesh,
    dt,
    direct;
    bg = T(BACKGROUND),
    omit_close = false,
    wrong_sign = false,
)
    L = T(LENGTH)
    n = last(layout)
    dx = L / T(n)
    h = T(dt)
    phase = copy(rows)
    charge = current = 0.0
    migrants = 0
    for closing in (false, true)
        lists = bins(T, phase, layout, dx)
        for (r, (lo, hi)) in enumerate(groups(layout))
            electric = mesh.Ex[lo:hi]
            halo = (mesh.Ex[mod1(lo - 1, n)], mesh.Ex[mod1(hi + 1, n)])
            for s in species_range
                ps = particles(T, phase, lists[r], s)
                ids = ps.which
                np = length(ids)
                iszero(np) && continue
                x = ps.x
                vx = shifted(phase, ids, T, 1)
                q, m = T(CHARGES[s]), T(MASSES[s])
                half = _cex_kick((; q, m), h)
                wrong_sign && (half = -half)
                geom = (L, dx, n, lo, hi, shape, halo)
                if closing
                    omit_close || launch(_dcp_finish!, np, vx, x, electric, half, geom...)
                    for (j, i) in enumerate(ids)
                        p = phase[i]
                        phase[i] = Marker(s, p.id, p.tag, p.x, (vx[j], p.v[2], p.v[3]), p.w)
                    end
                    continue
                end
                xn, vn = similar(x), similar(vx)
                masks = ntuple(_ -> zeros(Int32, np), direct ? 2 : 3)
                dest = zeros(Int32, np)
                if direct
                    wind = ntuple(_ -> zeros(np), 2)
                    launch(
                        _dcp_general_drift!,
                        np,
                        xn,
                        vn,
                        masks,
                        dest,
                        wind,
                        x,
                        vx,
                        ps.w,
                        electric,
                        q,
                        half,
                        h,
                        L,
                        dx,
                        n,
                        layout,
                        r - 1,
                        lo,
                        hi,
                        shape,
                        halo,
                    )
                    charge += sum(wind[1])
                    current += sum(wind[2])
                else
                    launch(_dcp_drift!, np, xn, vn, masks, x, vx, electric, half, h, geom...)
                end
                scan = map(cumsum, masks)
                @assert sum(last, scan) == np
                packetdata = (
                    xn,
                    vn,
                    shifted(phase, ids, T, 2),
                    shifted(phase, ids, T, 3),
                    ps.w,
                    [phase[i].id for i in ids],
                    [phase[i].tag for i in ids],
                )
                width = _dcp_words(T)
                stride = width + Int(direct)
                sends = [Vector{UInt64}(undef, stride * last(scan[c])) for c = 2:length(masks)]
                if direct
                    launch(
                        _dcp_pack_routed!,
                        np,
                        only(sends),
                        masks[2],
                        scan[2],
                        dest,
                        packetdata...,
                    )
                    packed = (packets = only(sends), sent = last(scan[2]))
                    st = (size = length(layout), rank = r - 1)
                    counts, offsets, payload = _dcp_routed_send(packed, st, T)
                    for dst = 0:length(layout)-1
                        outgoing = findall(d -> d == dst && dst != r - 1, dest)
                        @assert counts[dst+1] == width * length(outgoing)
                        for (k, j) in enumerate(outgoing)
                            off = Int(offsets[dst+1]) + (k - 1) * width
                            @assert isequal(
                                _dcp_read_record(payload, off, T),
                                map(a -> a[j], packetdata),
                            )
                        end
                    end
                else
                    launch(_dcp_pack!, np, sends, masks, scan, packetdata...)
                end
                for (j, i) in enumerate(ids)
                    p = phase[i]
                    ownerid =
                        _dcp_layout_owner(layout, 1 + floor(Int, Float64(xn[j]) / Float64(dx)))
                    direct && @assert dest[j] == ownerid
                    @assert (ownerid == r - 1) == (masks[1][j] == 1)
                    if ownerid != r - 1
                        c = findfirst(mask -> mask[j] != 0, masks)
                        direct || @assert ownerid == mod(r - 1 + (c == 2 ? -1 : 1), length(layout))
                        off = stride * (scan[c][j] - 1)
                        packet = sends[c-1]
                        direct && @assert packet[off+stride] == ownerid
                        rec = _dcp_read_record(packet, off, T)
                        @assert isequal(rec, map(a -> a[j], packetdata))
                        migrants += 1
                    end
                    phase[i] = Marker(s, p.id, p.tag, xn[j], (vn[j], p.v[2], p.v[3]), p.w)
                end
            end
        end
        closing || (mesh = host_field(T, shape, phase, layout; bg))
    end
    (; rows = phase, mesh, winding = (charge, current), migrants)
end

function bare(T)
    worst = gauss = 0.0
    modes = steps = moves = 0
    for schema in (T === Float64 ? (5:8) : (21:24)), p in (2, 4, 8), change in (false, true)
        case = experiment(schema)
        layout = collect(uniform(p))
        rows = initial_rows(case)
        mesh = host_field(T, case.shape, rows, layout)
        direct = case.migration == :arbitrary
        for step = 0:2
            ref = reference(case, step)
            if step > 0
                actual = advance(T, case.shape, rows, layout, mesh, DT, direct)
                rows, mesh = actual.rows, actual.mesh
                moves += actual.migrants
                direct && (worst = max(worst, check_values(T, actual.winding, ref.winding)))
            end
            cmp = (; rows = sort(rows; by = p -> p.id), mesh)
            worst = max(worst, check_physics(T, cmp, ref))
            gauss = max(gauss, residual(mesh))
            @assert gauss <= gauss_limit(T)
            if change && step == 1
                next = collect(planned_layout(case, rows, p))
                cfg = (n = (CELLS,), L = (T(LENGTH),), dx = (T(DX),))
                counts = zeros(Int64, CELLS)
                for row in rows
                    c = _dcp_restart_cell(T(row.x), cfg)
                    @assert c == cell(row)
                    counts[c] += 1
                end
                @assert next == _dcp_balanced_layout(counts, p, case.shape isa CIC ? 1 : 2)
                @assert _dcp_rebalance_loads(counts, layout, next).adopt
                for target in groups(next)
                    coverage = zeros(Int, target[2] - target[1] + 1)
                    for source in groups(layout)
                        words, src, dst = _dcp_restart_overlap(source, target)
                        for k = 1:words
                            @assert source[1] + src + k - 1 == target[1] + dst + k - 1
                            coverage[dst+k] += 1
                        end
                    end
                    @assert all(==(1), coverage)
                end
                @assert layout != next
                layout = next
            end
            steps += 1
        end
        modes += 1
    end
    println((; study = "qualification reference", T, modes, steps, moves, worst, gauss))
end
const A0 = DX / 8
const SLABS = ([13, 32], [4, 11, 16, 32], [2, 5, 7, 10, 16, 20, 27, 32])
pattern(j) = isodd(j) ? -1.0 : 1.0
fieldlaw(shape, a) = shape isa CIC ? a : a * (1 - a / DX)
function exact_phase(shape, m = 1024)
    shape isa CIC && return A0 * cos(1.0), -A0 * sin(1.0)
    eta = A0 / DX
    factor(c) = sqrt((1 - eta * (1 + c)) * (1 + c - eta * (1 + c * c)) / (1 + c))
    # t(theta) = integral_0^theta dphi / factor(cos(phi)).
    integrand(θ) = inv(factor(cos(θ)))
    function tau(θ)
        h = θ / m
        s = integrand(0.0) + integrand(θ)
        s += 4 * sum(j -> integrand(j * h), 1:2:m-1) + 2 * sum(j -> integrand(j * h), 2:2:m-2)
        s * h / 3
    end
    lo, hi = 0.0, pi / 2
    @assert tau(lo) < 1 < tau(hi)
    for k = 1:58
        mid = (lo + hi) / 2
        tau(mid) < 1 ? (lo = mid) : (hi = mid)
    end
    θ = (lo + hi) / 2
    a = A0 * cos(θ)
    v = -A0 * sin(θ) * factor(cos(θ))
    @assert abs(v^2 + fieldlaw(shape, a)^2 - fieldlaw(shape, A0)^2) < 1e-16
    a, v
end
function mode(T, shape, layout, steps, shift; omission = false, flip = false)
    bg = one(T)
    dt = T(1 / steps)
    drift = shift * DX / dt
    rows = [
        Marker(
            1,
            UInt64(j + 1),
            UInt32(j),
            DX * (j + 0.5) + A0 * pattern(j),
            (drift, 0.0, 0.0),
            DX,
        ) for j = 0:CELLS-1
    ]
    mesh = host_field(T, shape, rows, layout; bg)
    leak = 0.0
    g = 0.0
    trans = 0.0
    windingerr = 0.0
    countm = 0
    a = v = 0.0
    for step = 1:steps
        state = advance(
            T,
            shape,
            rows,
            layout,
            mesh,
            dt,
            shift != 0;
            bg,
            omit_close = omission,
            wrong_sign = flip,
        )
        rows, mesh = state.rows, state.mesh
        if shift != 0
            @assert state.migrants > 0
            countm += state.migrants
            windingerr = max(windingerr, maximum(abs.(state.winding .+ (shift * DX))))
        end
        evenparity = pattern(step * shift)
        a = rows[1].x - DX * (mod(step * shift, CELLS) + 0.5)
        v = rows[1].v[1] - drift
        F = fieldlaw(shape, a)
        for j = 0:CELLS-1
            x = DX * (mod(step * shift + j, CELLS) + 0.5) + pattern(j) * a
            u = drift + pattern(j) * v
            e = pattern(j) * evenparity * F
            trans = max(
                trans,
                abs(rows[j+1].x - x),
                abs(rows[j+1].v[1] - u),
                abs(Float64(mesh.Ex[j+1]) - e),
                abs(Float64(mesh.rho[j+1]) * DX / 2 - e),
            )
        end
        g = max(g, residual(mesh))
        energy = sum(p -> (p.v[1] - drift)^2, rows) + sum(x -> Float64(x)^2, mesh.Ex)
        leak = max(leak, abs(energy / CELLS / fieldlaw(shape, A0)^2 - 1))
    end
    (;
        a,
        v,
        F = pattern(shift * steps) * Float64(mesh.Ex[1]),
        leak,
        g,
        trans = trans / A0,
        windingerr,
        countm,
    )
end
orders(vals) = log2.(vals[1:end-1] ./ vals[2:end])
function convergence(shape)
    a, v = exact_phase(shape)
    @assert maximum(abs.((a, v) .- exact_phase(shape, 2048))) < 5e-15
    F = fieldlaw(shape, a)
    base = SLABS[end]
    times = [mode(Float64, shape, base, n, 0) for n in (8, 16, 32, 64)]
    phase = [hypot(t.a - a, t.v - v) / A0 for t in times]
    field = [abs(t.F - F) / A0 for t in times]
    leak = [t.leak for t in times]
    println((;
        study = "time",
        shape,
        a,
        v,
        F,
        phase,
        field,
        leak,
        ord = map(orders, (phase, field, leak)),
    ))
    for errs in (phase, field, leak)
        @assert all(x -> 1.85 <= x <= 2.15, orders(errs))
        @assert 0 < last(errs) < 1e-4
    end
    @assert maximum(t -> t.trans, times) < 2e-10
    @assert maximum(t -> t.g, times) < gauss_limit(Float64)
    if shape isa TSC
        omitted = abs(a - F) / A0
        @assert omitted > 1e-4
        println((; study = "omitted shape response", omitted))
    end
    bad = [
        mode(Float64, shape, base, 8, 0; omission = skip, flip = sign) for
        (skip, sign) in ((false, true), (true, false))
    ]
    wrong = [hypot(t.a - a, t.v - v) / A0 for t in bad]
    @assert minimum(wrong) > 1e-4
    println((; study = "sign, closing kick controls", shape, wrong))
    for T in (Float64, Float32)
        worst = defect = winding = gauss = 0.0
        countm = 0
        tol = T === Float64 ? 2e-10 : 0.003
        for layout in SLABS
            stationary = mode(T, shape, layout, 8, 0)
            for shift in (-39, 41)
                t = mode(T, shape, layout, 8, shift)
                worst = max(
                    worst,
                    hypot(t.a - stationary.a, t.v - stationary.v) / A0,
                    abs(t.F - stationary.F) / A0,
                )
                defect = max(defect, t.trans)
                winding = max(winding, t.windingerr)
                gauss = max(gauss, t.g)
                countm += t.countm
            end
        end
        println((; study = "discrete shift", T, shape, worst, defect, winding, gauss, countm))
        @assert max(worst, defect) < tol && gauss <= gauss_limit(T) && winding < tol * A0
    end
end

function projection(shape, n, m, seed)
    dx = LENGTH / n
    a = 0.25
    p = shape isa CIC ? 2 : 3
    rng = Xoshiro(seed)
    rows = Vector{Marker}(undef, m)
    for j = 1:m
        x = seed == 0 ? LENGTH * (j - 0.5) / m : LENGTH * rand(rng)
        w = LENGTH / m * (1 + a * cospi(2 * x / LENGTH))
        rows[j] = Marker(1, UInt64(j), 0x00000000, x, (0.0, 0.0, 0.0), w)
    end
    layout = [n ÷ 8, 5n ÷ 16, n ÷ 2, n]
    mesh = host_field(Float64, shape, rows, layout; bg = 1.0)
    @assert residual(mesh) <= gauss_limit(Float64)
    r = -2sum(i -> cospi(2(i - 1) / n) * mesh.rho[i], 1:n) / (n * a)
    e = -2sum(i -> sinpi(2(i - 0.5) / n) * mesh.Ex[i], 1:n) * (2pi / LENGTH) / (n * a)
    normalized = (r, e)
    ideal = (sinc(1 / n)^p, sinc(1 / n)^(p - 1))
    (; normalized, ideal)
end
function mesh_noise(shape)
    cases = [projection(shape, n, n * 128, 0) for n in (16, 32, 64, 128)]
    errors = [abs.(t.normalized .- 1.0) for t in cases]
    discrepancy = maximum(x -> maximum(abs.(x.normalized .- x.ideal)), cases)
    for i = 1:2
        e = [v[i] for v in errors]
        @assert all(p -> abs(p - 2) < 0.1, orders(e)) && last(e) < 0.0005
        println((;
            study = "mesh",
            shape,
            observable = i,
            errors = e,
            order = orders(e),
            discrepancy,
        ))
    end
    levels = [512, 2048, 8192]
    reference = sqrt(2 / 0.25^2 + 0.5)
    ensemble = [
        map(1:64) do seed
            t = projection(shape, 32, m, seed)
            abs2.(t.normalized .- t.ideal)
        end for m in levels
    ]
    for i = 1:2
        rms = [sqrt(sum(x -> x[i], samples) / length(samples)) for samples in ensemble]
        order = log(first(rms) / last(rms)) / log(last(levels) / first(levels))
        scale = rms .* sqrt.(levels)
        println((; study = "noise", shape, observable = i, rms, order, scale, reference))
        @assert abs(order - 0.5) < 0.12 && maximum(abs.(scale ./ reference .- 1.0)) < 0.30
    end
end
for T in (Float64, Float32)
    bare(T)
end
for shape in (CIC(), TSC())
    convergence(shape)
    mesh_noise(shape)
end
println((; result = "passed host arithmetic checks", rss = Sys.maxrss()))
