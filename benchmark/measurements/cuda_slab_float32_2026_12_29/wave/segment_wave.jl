# One physical GPU. Each logical segment has its own device buffers.
# The host relays halos and compacted payloads between segments and combines
# scalar moments. This is not an MPI, multi-GPU, or scaling qualification.
using HybridPlasmaPIC, Random
import CUDA
CUDA.functional() || error("This experiment requires an NVIDIA GPU")
CUDA.allowscalar(false)
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
K === nothing && error("HybridPlasmaPICCUDAExt did not load")
if haskey(ENV, "HPIC_EXPECT_ROOT")
    @assert realpath(pkgdir(HybridPlasmaPIC)) == realpath(ENV["HPIC_EXPECT_ROOT"])
end

const CELLS = 32
const LENGTH = 16.0
const DX = LENGTH / CELLS
const A0 = DX / 8
const SLABS = ([13, 32], [4, 11, 16, 32], [2, 5, 7, 10, 16, 20, 27, 32])
const ID_BASE = UInt64(1) << 61
const TAG_BASE = UInt32(1) << 31
pattern(j) = isodd(j) ? -1.0 : 1.0
fieldlaw(shape, a) = shape isa CIC ? a : a * (1 - a / DX)
gauss_limit(::Type{Float64}) = 1024eps(Float64)
gauss_limit(::Type{Float32}) = 64eps(Float32)
orders(vals) = log2.(vals[1:end-1] ./ vals[2:end])
width(st) = st.slab.upper - st.slab.lower + 1
geom(st, shape) = (
    only(st.configuration.L),
    only(st.configuration.dx),
    only(st.configuration.n),
    st.slab.lower,
    st.slab.upper,
    shape,
)
launch(st, f, n, args...) = K._ch_launch!(st, "segmented wave", f, n, args...)

function segments(T, shape, layout, dt)
    n = last(layout)
    P = length(layout)
    K._dcp_check_layout(layout, n, P, shape isa CIC ? 1 : 2)
    configuration =
        (n = (n,), L = (T(LENGTH),), dx = (T(LENGTH / n),), dt = T(dt), background_charge = one(T))
    owners = K._ch_device_vector(layout)
    map(1:P) do r
        slab = K._dcp_slab(layout, r - 1, P)
        m = slab.upper - slab.lower + 1
        fields = K._dcp_fields(T, m)
        scratch = similar(fields.rho)
        charge_halo = similar(scratch, m + K._dcp_charge_halo_width(shape))
        status = K._CHStatus(undef, 3)
        stream = CUDA.stream()
        @assert CUDA.device(fields.Ex) == CUDA.device()
        (;
            rank = r - 1,
            size = P,
            configuration,
            owners,
            slab,
            fields,
            scratch,
            charge_halo,
            status,
            stream,
        )
    end
end

# Keep the local charge, scan and force evaluation on the device. The host
# provides periodic neighbors, prefix offsets, and the sums of scalar means.
function field!(states, shape, sources)
    T = eltype(first(states).fields.rho)
    n = only(first(states).configuration.n)
    dx = only(first(states).configuration.dx)
    outgoing = map(states, sources) do st, ps
        fill!(st.charge_halo, zero(T))
        launch(
            st,
            K._dcp_charge!,
            length(ps.x),
            st.charge_halo,
            ps.x,
            ps.w,
            -one(T),
            geom(st, shape)...,
        )
        K._dcp_outgoing_charge(st, shape, width(st))
    end
    charge_means = map(states) do st
        left = outgoing[st.slab.left+1]
        right = outgoing[st.slab.right+1]
        incoming = shape isa CIC ? left : ((left[2][1], left[2][2]), right[1])
        K._dcp_merge_charge!(st, st.fields.rho, shape, incoming)
        K._dcp_owned_mean(st, st.fields.rho)
    end
    mean = sum(charge_means)
    @assert mean isa T
    tails = map(states) do st
        launch(st, K._dcp_gauss_increment!, width(st), st.scratch, st.fields.rho, mean, dx)
        accumulate!(+, st.fields.Ex, st.scratch)
        K._dcp_scalar(st.fields.Ex, width(st), st)
    end
    tail = sum(tails)
    offset = zero(T)
    means = T[]
    for (r, st) in enumerate(states)
        launch(st, K._dcp_close_prefix!, width(st), st.fields.Ex, st.slab.lower, n, offset, tail)
        push!(means, K._dcp_owned_mean(st, st.fields.Ex))
        offset += tails[r]
    end
    gauge = sum(means)
    for st in states
        launch(st, K._dcp_field_mean!, width(st), st.fields.Ex, gauge)
    end
    return nothing
end

function faces(states, shape)
    map(states) do st
        T = eltype(st.fields.Ex)
        shape isa CIC && return (zero(T), zero(T))
        left = states[st.slab.left+1]
        right = states[st.slab.right+1]
        (K._dcp_scalar(left.fields.Ex, width(left), left), K._dcp_scalar(right.fields.Ex, 1, right))
    end
end

function observe(states)
    rho = reduce(vcat, [Array(st.fields.rho) for st in states])
    Ex = reduce(vcat, [Array(st.fields.Ex) for st in states])
    wide = Float64.(Ex)
    dx = LENGTH / length(rho)
    defect = (wide .- circshift(wide, 1)) ./ dx .- Float64.(rho)
    gauss = maximum(abs, defect .+ sum(Float64, rho) / length(rho))
    @assert gauss <= gauss_limit(eltype(rho))
    (; rho, Ex, gauss)
end

# Each marker has weight dx and charge -1. The transverse velocities are
# passive and deliberately distinct, as are all high-bit IDs and tags.
function initial(T, st, drift)
    js = (st.slab.lower-1):(st.slab.upper-1)
    x = T[DX * (j + 0.5) + A0 * pattern(j) for j in js]
    vx = fill(T(drift), length(js))
    vy = T[j / 64 for j in js]
    vz = T[-(j + 1) / 32 for j in js]
    w = fill(T(DX), length(js))
    ids = UInt64[ID_BASE + UInt64(j) for j in js]
    tags = UInt32[TAG_BASE + UInt32(j) for j in js]
    map(K._ch_device_vector, (x, vx, vy, vz, w, ids, tags))
end

sources(rows) = [(x = p[1], w = p[5]) for p in rows]

# The stationary control stays in its own cells. The translated control
# traverses a complete period plus several extra cells in either direction.
function drift!(st, ps, w, halo, shape, direct, half)
    m = width(st)
    T = eltype(ps[1])
    h = st.configuration.dt
    geo = geom(st, shape)
    if direct
        rt = w.arbitrary
        launch(
            st,
            K._dcp_general_drift!,
            m,
            w.x,
            w.vx,
            w.masks,
            rt.destination,
            rt.winding,
            ps[1],
            ps[2],
            ps[5],
            st.fields.Ex,
            -one(T),
            half,
            h,
            geo[1:3]...,
            st.owners,
            st.rank,
            geo[4:6]...,
            halo,
        )
    else
        launch(
            st,
            K._dcp_drift!,
            m,
            w.x,
            w.vx,
            w.masks,
            ps[1],
            ps[2],
            st.fields.Ex,
            half,
            h,
            geo...,
            halo,
        )
    end
    for c = 1:(direct ? 2 : 3)
        accumulate!(+, w.scan[c], w.masks[c])
    end
    kept = Int(K._dcp_scalar(w.scan[1], m, st))
    if !direct
        @assert kept == m
        return (; kept, winding = (0.0, 0.0), sent = 0, routes = nothing)
    end
    sent = Int(K._dcp_scalar(w.scan[2], m, st))
    @assert kept + sent == m
    winding = map(sum, w.arbitrary.winding)
    pkt = K._CHI(undef, K._dcp_routed_words(T) * sent)
    if sent > 0
        launch(
            st,
            K._dcp_pack_routed!,
            m,
            pkt,
            w.masks[2],
            w.scan[2],
            w.arbitrary.destination,
            w.x,
            w.vx,
            ps[3],
            ps[4],
            ps[5],
            ps[6],
            ps[7],
        )
    end
    # The actual host packet grouper strips the temporary destination word.
    routes = K._dcp_routed_send((; packets = Array(pkt), sent), st, T)
    (; kept, winding, sent, routes)
end

function settle!(st, ps, dest, w, out, shape, direct)
    m = width(st)
    kept = out[st.rank+1].kept
    if kept > 0
        launch(
            st,
            K._dcp_keep!,
            m,
            dest,
            w.masks,
            w.scan,
            w.x,
            w.vx,
            ps[3],
            ps[4],
            ps[5],
            ps[6],
            ps[7],
        )
    end
    if direct
        packet = UInt64[]
        for batch in out
            counts, offsets, data = batch.routes
            k = st.rank + 1
            first = Int(offsets[k]) + 1
            count = Int(counts[k])
            count > 0 && append!(packet, @view data[first:first+count-1])
        end
        T = eltype(ps[1])
        @assert length(packet) == K._dcp_words(T) * (m - kept)
        if kept < m
            launch(st, K._dcp_unpack!, m - kept, dest, K._ch_device_vector(packet), kept)
        end
    end
    launch(st, K._dcp_owned!, m, dest[1], geom(st, shape)..., nothing)
    return nothing
end

function mode(T, shape, layout, steps, shift; omission = false, flip = false)
    dt = T(1 / steps)
    direct = !iszero(shift)
    drift = shift * DX / dt
    half = K._cex_kick((q = -one(T), m = one(T)), dt)
    flip && (half = -half)
    states = segments(T, shape, layout, dt)
    rows = [initial(T, st, drift) for st in states]
    dest = [map(similar, ps) for ps in rows]
    work = [K._dcp_motion(width(st), direct, T) for st in states]
    field!(states, shape, sources(rows))
    leak = g = trans = windingerr = 0.0
    countm = 0
    a = v = F = 0.0
    for step = 1:steps
        opening = faces(states, shape)
        out = map(states, rows, work, opening) do st, ps, w, halo
            drift!(st, ps, w, halo, shape, direct, half)
        end
        if direct
            sent = sum(p -> p.sent, out)
            @assert sent > 0
            countm += sent
            for i = 1:2
                total = sum(p -> p.winding[i], out)
                windingerr = max(windingerr, abs(total + shift * DX))
            end
        end
        for r in eachindex(states)
            settle!(states[r], rows[r], dest[r], work[r], out, shape, direct)
        end
        rows, dest = dest, rows
        field!(states, shape, sources(rows))
        closing = faces(states, shape)
        for (r, st) in enumerate(states)
            omission && continue
            launch(
                st,
                K._dcp_finish!,
                width(st),
                rows[r][2],
                rows[r][1],
                st.fields.Ex,
                half,
                geom(st, shape)...,
                closing[r],
            )
        end

        # Full downloads serve the audit only. Never feed observations back
        # into the device integrator.
        mesh = observe(states)
        g = max(g, mesh.gauss)
        host = [map(Array, ps) for ps in rows]
        x, vx, vy, vz, mass, ids, tags = ntuple(i -> reduce(vcat, [p[i] for p in host]), 7)
        order = sortperm(ids)
        a = Float64(x[order[1]]) - DX * (mod(step * shift, CELLS) + 0.5)
        v = Float64(vx[order[1]]) - drift
        evenparity = pattern(step * shift)
        F = evenparity * Float64(mesh.Ex[1])
        for j = 0:CELLS-1
            k = order[j+1]
            @assert ids[k] == ID_BASE + UInt64(j) && tags[k] == TAG_BASE + UInt32(j)
            @assert vy[k] == j / 64 && vz[k] == -(j + 1) / 32 && mass[k] == DX
            expected_x = DX * (mod(step * shift + j, CELLS) + 0.5) + pattern(j) * a
            expected_v = drift + pattern(j) * v
            e = pattern(j) * evenparity * fieldlaw(shape, a)
            trans = max(
                trans,
                abs(x[k] - expected_x),
                abs(vx[k] - expected_v),
                abs(Float64(mesh.Ex[j+1]) - e),
                abs(Float64(mesh.rho[j+1]) * DX / 2 - e),
            )
        end
        energy = sum(u -> (Float64(u) - drift)^2, vx) + sum(e -> Float64(e)^2, mesh.Ex)
        leak = max(leak, abs(energy / CELLS / fieldlaw(shape, A0)^2 - 1))
    end
    (; a, v, F, leak, g, trans = trans / A0, windingerr, countm)
end
# A'²+F(A)²=F(A0)². In the TSC case A=A0 cos(theta) cancels the
# square-root singularity at the turning point before quadrature.
function exact_phase(shape, m = 1024)
    shape isa CIC && return A0 * cos(1.0), -A0 * sin(1.0)
    eta = A0 / DX
    factor(c) = sqrt((1 - eta * (1 + c)) * (1 + c - eta * (1 + c * c)) / (1 + c))
    integrand(theta) = inv(factor(cos(theta)))
    function tau(theta)
        h = theta / m
        s = integrand(0.0) + integrand(theta)
        s += 4sum(j -> integrand(j * h), 1:2:m-1) + 2sum(j -> integrand(j * h), 2:2:m-2)
        s * h / 3
    end
    lo, hi = 0.0, pi / 2
    @assert tau(lo) < 1 < tau(hi)
    for k = 1:58
        mid = (lo + hi) / 2
        tau(mid) < 1 ? (lo = mid) : (hi = mid)
    end
    theta = (lo + hi) / 2
    a = A0 * cos(theta)
    v = -A0 * sin(theta) * factor(cos(theta))
    @assert abs(v^2 + fieldlaw(shape, a)^2 - fieldlaw(shape, A0)^2) < 1e-16
    a, v
end

function time_study(shape)
    a, v = exact_phase(shape)
    @assert maximum(abs.((a, v) .- exact_phase(shape, 2048))) < 5e-15
    F = fieldlaw(shape, a)
    levels = (8, 16, 32, 64)
    times = [mode(Float64, shape, SLABS[end], n, 0) for n in levels]
    phase = [hypot(t.a - a, t.v - v) / A0 for t in times]
    field = [abs(t.F - F) / A0 for t in times]
    leak = [t.leak for t in times]
    gauss = maximum(t -> t.g, times)
    symmetry = maximum(t -> t.trans, times)
    println((;
        study = "time",
        shape,
        levels,
        a,
        v,
        F,
        phase,
        field,
        leak,
        gauss,
        symmetry,
        orders = map(orders, (phase, field, leak)),
    ))
    for errors in (phase, field, leak)
        @assert all(p -> 1.85 <= p <= 2.15, orders(errors))
        @assert 0 < last(errors) < 1e-4
    end
    @assert symmetry < 2e-10
    if shape isa TSC
        omitted = abs(a - F) / A0
        @assert omitted > 1e-4
        println((; study = "omitted shape response", omitted))
    end
    bad = [
        mode(Float64, shape, SLABS[end], 8, 0; omission = skip, flip = sign) for
        (skip, sign) in ((false, true), (true, false))
    ]
    wrong = [hypot(t.a - a, t.v - v) / A0 for t in bad]
    @assert minimum(wrong) > 1e-4
    println((; study = "sign, closing kick controls", shape, wrong))
end

function shift_study(T, shape)
    worst = defect = winding = gauss = 0.0
    countm = 0
    tol = T === Float64 ? 2e-10 : 0.003
    for layout in SLABS
        stationary = mode(T, shape, layout, 8, 0)
        for shift in (-39, 41)
            t = mode(T, shape, layout, 8, shift)
            err = max(
                hypot(t.a - stationary.a, t.v - stationary.v) / A0,
                abs(t.F - stationary.F) / A0,
            )
            worst = max(worst, err)
            defect = max(defect, t.trans)
            winding = max(winding, t.windingerr)
            gauss = max(gauss, t.g)
            countm += t.countm
            println((;
                study = "discrete shift",
                T,
                shape,
                layout,
                shift,
                err,
                symmetry = t.trans,
                winding_error = t.windingerr,
                gauss_error = t.g,
                transfers = t.countm,
            ))
        end
    end
    println((; study = "shift worst", T, shape, worst, defect, winding, gauss, countm))
    @assert max(worst, defect) < tol && gauss <= gauss_limit(T) && winding < tol * A0
end

function projection(states, shape, m, seed)
    n = only(first(states).configuration.n)
    a = 0.25
    p = shape isa CIC ? 2 : 3
    rng = Xoshiro(seed)
    x = seed == 0 ? [LENGTH * (j - 0.5) / m for j = 1:m] : [LENGTH * rand(rng) for _ = 1:m]
    dx = LENGTH / n
    grouped = map(states) do st
        xs = filter(y -> (st.slab.lower - 1) * dx <= y < st.slab.upper * dx, x)
        weights = [(LENGTH / m) * (1 + a * cospi(2 * y / LENGTH)) for y in xs]
        (x = K._ch_device_vector(xs), w = K._ch_device_vector(weights))
    end
    @assert sum(p -> length(p.x), grouped) == m
    field!(states, shape, grouped)
    mesh = observe(states)
    r = -2sum(i -> cospi(2 * (i - 1) / n) * mesh.rho[i], 1:n) / (n * a)
    e = -2sum(i -> sinpi(2 * (i - 0.5) / n) * mesh.Ex[i], 1:n) * (2pi / LENGTH) / (n * a)
    normalized = (r, e)
    ideal = (sinc(1 / n)^p, sinc(1 / n)^(p - 1))
    (; normalized, ideal)
end

function split_mesh(n, shape)
    segments(Float64, shape, [n ÷ 8, 5n ÷ 16, n ÷ 2, n], 1 / 32)
end

function mesh_study(shape)
    levels = (16, 32, 64, 128)
    cases = [projection(split_mesh(n, shape), shape, n * 128, 0) for n in levels]
    discrepancy = maximum(x -> maximum(abs.(x.normalized .- x.ideal)), cases)
    for (i, observable) in enumerate((:rho, :Ex))
        e = [abs(t.normalized[i] - 1) for t in cases]
        println((;
            study = "mesh",
            shape,
            observable,
            levels,
            errors = e,
            order = orders(e),
            discrepancy,
        ))
        @assert all(p -> abs(p - 2) < 0.1, orders(e)) && last(e) < 0.0005
    end
end

function noise_study(shape)
    levels = [512, 2048, 8192]
    reference = sqrt(2 / 0.25^2 + 0.5)
    states = split_mesh(32, shape)
    ensemble = [
        map(1:64) do seed
            t = projection(states, shape, m, seed)
            abs2.(t.normalized .- t.ideal)
        end for m in levels
    ]
    for (i, observable) in enumerate((:rho, :Ex))
        rms = [sqrt(sum(x -> x[i], samples) / length(samples)) for samples in ensemble]
        order = log(first(rms) / last(rms)) / log(last(levels) / first(levels))
        scale = rms .* sqrt.(levels)
        println((; study = "noise", shape, observable, levels, rms, order, scale, reference))
        @assert abs(order - 0.5) < 0.12 && maximum(abs.(scale ./ reference .- 1.0)) < 0.30
    end
end

function main(args)
    choices = ("time", "shift", "mesh", "noise")
    active = isempty(args) ? choices : Tuple(args)
    all(s -> s in choices, active) || error("Expected [time] [shift] [mesh] [noise]")
    dev = CUDA.device()
    println((;
        scope = "one physical GPU, host relay, no MPI",
        active,
        source = pkgdir(HybridPlasmaPIC),
        version = VERSION,
        threads = Threads.nthreads(),
        cuda = pkgversion(CUDA),
        gpu = CUDA.name(dev),
        parent = string(CUDA.parent_uuid(dev)),
        driver_api = CUDA.driver_version(),
        runtime = CUDA.runtime_version(),
    ))
    flush(stdout)
    for shape in (CIC(), TSC())
        for run in active
            trial = @timed begin
                if run == "time"
                    time_study(shape)
                elseif run == "shift"
                    for T in (Float64, Float32)
                        shift_study(T, shape)
                    end
                elseif run == "mesh"
                    mesh_study(shape)
                else
                    noise_study(shape)
                end
            end
            CUDA.synchronize()
            println((;
                completed = run,
                shape,
                seconds_including_compilation = trial.time,
                host_allocations_bytes = trial.bytes,
                peak_process_rss = Sys.maxrss(),
                pool_bytes_in_use = CUDA.used_memory(),
            ))
            flush(stdout)
        end
    end
    @assert CUDA.device() == dev
    println("Passed single-GPU segment checks for ", join(active, ", "))
end
main(ARGS)
