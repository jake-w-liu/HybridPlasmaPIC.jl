# raycon_driver.jl — programmatic equivalent of RAYCON's main.m driver loop:
# antenna launch, propagation, conversion detection, ray splitting, bookkeeping.

"""
    launch_ray(prob; s, theta, kr, kz, m=0.0) -> Vector{Float64}

Antenna launch (main.m): map the flux-coordinate antenna position `(s, θ)` to
`(R, Z)`, then adjust the wavevector onto the dispersion surface holding the
poloidal mode contribution `kθ = m/ρ` fixed ([`adjust_to_dispersion`](@ref)).
`kr`, `kz` are the antenna guesses (`kant[1]`, `kant[3]`).
"""
function launch_ray(prob::RayconProblem; s::Real, theta::Real, kr::Real, kz::Real, m::Real = 0.0)
    pos = map_flux(prob.eq, s, theta)
    # sin(Float64(π)) leaves a tiny Z at an exactly equatorial launch.
    # On a perpendicular ray this can create a spurious Doppler width
    # below the resolution of a cyclotron crossing. Keep the flux mesh
    # and the stored surface quadrature unchanged.
    z = pos.z
    if iszero(prob.kphi) &&
       iszero(m) &&
       !_old_ray_intervals() &&
       abs(Float64(theta)) <= 2π &&
       iszero(rem(Float64(theta), Float64(π)))
        z = copysign(0.0, z)
    end
    return adjust_to_dispersion(prob, (pos.r, z, kr, kz); m)
end

"""
    trace_rays(prob; s, theta, kr, kz, m=0.0, sigma_span=5e-2,
               max_conversions=3, rtol=1e-6, atol=1e-7) -> NamedTuple

Trace a ray with mode-conversion splitting (the main.m 'Con' loop): launch
from the antenna, integrate until a conversion event or the end of the ray-
parameter span; at each valid conversion record `(τ, β, saddle)`, queue the
TRANSMITTED ray as a new initial condition and continue the incident ray as
the CONVERTED one (upstream convention). After `max_conversions` splits
(upstream limit 3; `0` disables splitting) the ray keeps tracing without
further conversion detection — upstream stops the ray there instead, losing
the remaining trajectory. Conversion analysis runs for `:cld2x2`
(MATLAB-pinned) and `:cld3x3` (the corrected extension of upstream's
sign-broken 3×3 layer; see `docs/RAY_TRACING.md`).

Returns `(; rays, conversions)`:
  * `rays` — vector of `(; parent, sigma, y, status)` per traced ray
    (`parent = 0` for the antenna ray, otherwise the index of the ray whose
    conversion spawned it);
  * `conversions` — vector of `(; ray, sigma, conversion::RayconConversion)`.

With `amplitude = true` the result also carries `amplitude` — one entry per
ray with the WKB transport along it (`sigma`, `y`, focusing tensor `W`,
`lnE2`, tube log-power `lnP`, `phase`, per-species deposition `dep`, `inkspace`, `nmaslov`,
`status`): the antenna ray starts from `W0` (default: the flux-surface-aligned
[`antenna_focusing`](@ref)), `lnE20`, `phase0`; at each conversion the
TRANSMITTED child inherits the focusing tensor with `lnE² − 2πη²`, the same
reduction of `lnP` and a fresh
deposition ledger, while the CONVERTED continuation gains `ln|β|²` in both, `arg β`,
and a re-matched focusing tensor (upstream 'Trs'/'Cnv' Amp blocks).
A ray born from a parent whose power was already absorbed has the status
`:parent_absorbed` and an empty history.
`damping = false` disables collisional-less absorption/deposition.
"""
function trace_rays(
    prob::RayconProblem;
    s::Real,
    theta::Real,
    kr::Real,
    kz::Real,
    m::Real = 0.0,
    sigma_span::Real = 5e-2,
    max_conversions::Integer = 3,
    rtol::Real = 1e-6,
    atol::Real = 1e-7,
    amplitude::Bool = false,
    W0::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
    lnE20::Real = 0.0,
    phase0::Real = 0.0,
    damping::Bool = true,
)
    span = Float64(sigma_span)
    isfinite(span) && span > 0 ||
        throw(ArgumentError("sigma_span must be positive and finite in Float64"))
    max_conversions >= 0 || throw(ArgumentError("max_conversions must be ≥ 0"))
    y0 = launch_ray(prob; s, theta, kr, kz, m)

    queue = [(parent = 0, y = y0, sigma0 = 0.0)]
    rays = @NamedTuple{parent::Int, sigma::Vector{Float64}, y::Matrix{Float64}, status::Symbol}[]
    conversions = @NamedTuple{ray::Int, sigma::Float64, conversion::RayconConversion}[]

    while !isempty(queue)
        item = popfirst!(queue)
        segs_sigma = Float64[]
        segs_y = Float64[]
        y = collect(item.y)
        σ = item.sigma0
        nconv = 0
        nseg = 0
        status = :end_of_span
        while σ < span
            (nseg += 1) <= 50 || (status = :segment_limit; break)
            # conversion detection while the per-ray cap has headroom (with
            # max_conversions = 0 the ray traces the full span); supported for
            # :cld2x2 (MATLAB-pinned) and :cld3x3 (corrected extension)
            det = prob.model in (:cld2x2, :cld3x3) && nconv < max_conversions
            # A child can start on the falling side of the same crossing.
            # A continuation can also retain a tiny negative slope from
            # the root solve. Arm each monitor once it has risen.
            leaving_conversion = nseg == 1 ? item.parent != 0 : !_old_ray_intervals()
            tr = integrate_ray(
                prob,
                y,
                σ,
                span;
                rtol,
                atol,
                detect_conversion = det,
                leaving_conversion,
            )
            append!(segs_sigma, tr.sigma)
            append!(segs_y, vec(tr.y))
            status = tr.status
            if tr.status !== :conversion_event
                break
            end
            σ = tr.sigma[end]
            y = tr.y[:, end]
            # a failed analysis (saddle outside the plasma, degenerate normal
            # form, non-converging polarization) skips the split and lets the
            # ray continue — upstream's abort-conversion path
            conv = try
                analyze_conversion(prob, y, tr.zdot, tr.zddot)
            catch e
                (e isa DomainError || e isa ArgumentError || e isa ErrorException) || rethrow()
                nothing
            end
            rayidx = length(rays) + 1        # index this ray will get below
            if conv !== nothing && is_valid(conv)
                nconv += 1
                push!(conversions, (; ray = rayidx, sigma = σ, conversion = conv))
                push!(queue, (parent = rayidx, y = collect(conv.transmitted), sigma0 = σ))
                # incident ray continues as the converted ray from the stop point
            end
            # resume from the stop point with a fresh monitor history
            # (upstream propagate restart)
            σ >= span && break
        end
        if isempty(segs_sigma)
            # A transmitted ray born exactly at the final parameter still has
            # its launch sample and zero path length.
            push!(segs_sigma, σ)
            append!(segs_y, y)
        end
        coordinates = reshape(segs_y, 4, length(segs_sigma))
        push!(rays, (; parent = item.parent, sigma = segs_sigma, y = coordinates, status))
    end
    if !amplitude
        return (; rays, conversions)
    end
    amp = _amplitude_pass(prob, rays, conversions, y0; W0, lnE20, phase0, damping, rtol, atol)
    return (; rays, conversions, amplitude = amp)
end

# Earlier resolved maps used the rounded endpoint of each amplitude
# integration even when it missed the split by a floating-point spacing.
const _legacy_split_replay = Base.ScopedValues.ScopedValue(false)

# Amplitude reconstruction along an already-traced ray tree: re-integrate the
# amplitude transport over each ray's σ range, applying the conversion
# bookkeeping at every split (transmitted child: lnE² − 2πη², deposition
# reset, focusing tensor carried over — upstream 'Trs'; converted
# continuation: lnE² + ln|β|², phase + arg β, focusing tensor re-matched via
# Slam — upstream 'Cnv'). The j-th recorded conversion spawned ray j+1, and
# parents always precede children, so a single forward pass suffices.
function _amplitude_pass(
    prob::RayconProblem,
    rays,
    conversions,
    y0::Vector{Float64};
    W0::Union{Nothing,AbstractMatrix{<:Real}},
    lnE20::Real,
    phase0::Real,
    damping::Bool,
    rtol::Real,
    atol::Real,
)
    W0v = W0 === nothing ? antenna_focusing(prob, y0) : Matrix{Float64}(W0)
    nrays = length(rays)
    ns = length(prob.amass)
    # spawn packets: (W, lnE2, phase) at each ray's birth; a child stays
    # `nothing` if its parent's amplitude transport failed before the split
    spawnW = Vector{Union{Nothing,Matrix{Float64}}}(nothing, nrays)
    spawnln = fill(Float64(lnE20), nrays)
    spawnlnP = copy(spawnln)
    spawnph = fill(Float64(phase0), nrays)
    spawnW[1] = W0v
    # rays whose parent lost its power before the conversion that spawned them
    unpowered = falses(nrays)
    unpowered_children!(parent) =
        for (j, conversion) in enumerate(conversions)
            conversion.ray == parent && spawnW[j+1] === nothing && (unpowered[j+1] = true)
        end
    out = Vector{
        @NamedTuple{
            sigma::Vector{Float64},
            y::Matrix{Float64},
            W::Matrix{Float64},
            lnE2::Vector{Float64},
            lnP::Vector{Float64},
            phase::Vector{Float64},
            dep::Matrix{Float64},
            inkspace::Vector{Bool},
            nmaslov::Int,
            status::Symbol,
        }
    }(
        undef,
        nrays,
    )
    for i = 1:nrays
        if spawnW[i] === nothing
            unpowered[i] && unpowered_children!(i)
            out[i] = (;
                sigma = Float64[],
                y = zeros(4, 0),
                W = zeros(3, 0),
                lnE2 = Float64[],
                lnP = Float64[],
                phase = Float64[],
                dep = zeros(ns, 0),
                inkspace = Bool[],
                nmaslov = 0,
                status = unpowered[i] ? :parent_absorbed : :parent_amplitude_unavailable,
            )
            continue
        end
        r = rays[i]
        σ0 = r.sigma[1]
        σend = r.sigma[end]
        # this ray's own conversion events, in σ order (already sorted)
        events = [(j, conversions[j]) for j = 1:length(conversions) if conversions[j].ray == i]
        Wcur = spawnW[i]::Matrix{Float64}
        lncur = spawnln[i]
        lnPcur = spawnlnP[i]
        phcur = spawnph[i]
        segs = AmplitudeTrace[]
        σa = σ0
        ya = r.y[:, 1]
        status = r.status
        ok = true
        for (j, ev) in events
            tr = integrate_ray_amplitude(
                prob,
                ya,
                Wcur,
                σa,
                ev.sigma;
                lnE20 = lncur,
                lnP0 = lnPcur,
                phase0 = phcur,
                damping,
                rtol,
                atol,
            )
            push!(segs, tr)
            if tr.status !== :end_of_span
                status = tr.status
                ok = false
                break
            end
            # Adding the rounded final interval can land one spacing on
            # either side of the split. The incident endpoint and the
            # converted launch describe the same event. Keep the actual
            # launch time if the whole segment was below the step floor.
            if length(tr.sigma) > 1 && !_old_ray_intervals() && !_legacy_split_replay[]
                tr.sigma[end] = ev.sigma
            end
            uend = vcat(tr.y[:, end], tr.W[:, end], tr.lnE2[end], tr.phase[end], tr.dep[:, end])
            if tr.inkspace[end]
                # conversion bookkeeping lives in x-space: transform back
                # (upstream 'convert_list' does the same temporary k→x switch)
                _, mok = _maslov!(uend, true)
                if !mok
                    status = :caustic_failure
                    ok = false
                    break
                end
            end
            Wcur = [uend[5] uend[6]; uend[6] uend[7]]
            lncur = uend[8]
            lnPcur = tr.lnP[end]
            phcur = uend[9]
            cv = ev.conversion
            # transmitted child (ray j+1): same W, amplitude reduced by the
            # transmission factor, fresh deposition ledger
            spawnW[j+1] = copy(Wcur)
            spawnln[j+1] = lncur - 2π * cv.eta2
            spawnlnP[j+1] = lnPcur - 2π * cv.eta2
            spawnph[j+1] = phcur
            # converted continuation of THIS ray
            lncur += log(abs2(cv.beta))
            lnPcur += log(abs2(cv.beta))
            phcur += angle(cv.beta)
            Wcur = _slam_matching(Wcur, cv.gdalf, cv.gdlam)
            σa = ev.sigma
            ya = collect(cv.converted)
        end
        if ok && σend > σa
            tr = integrate_ray_amplitude(
                prob,
                ya,
                Wcur,
                σa,
                σend;
                lnE20 = lncur,
                lnP0 = lnPcur,
                phase0 = phcur,
                damping,
                rtol,
                atol,
            )
            push!(segs, tr)
            tr.status === :end_of_span || (status = tr.status)
        end
        if isempty(segs) || (ok && σend == σa && !_old_ray_intervals())
            # A stopped branch can have only its launch sample. At a split
            # with no subsequent step, record the converted power before
            # returning so the incoming power is not counted a second time.
            push!(
                segs,
                AmplitudeTrace(
                    [σa],
                    reshape(copy(ya), 4, 1),
                    reshape([Wcur[1, 1], Wcur[1, 2], Wcur[2, 2]], 3, 1),
                    [lncur],
                    [lnPcur],
                    [phcur],
                    zeros(ns, 1),
                    Bool[false],
                    0,
                    status,
                ),
            )
        end
        status === :absorbed && unpowered_children!(i)
        out[i] = _join_amplitude_segments(segs, ns, status)
    end
    return out
end

# Each segment restarts its local deposition origin. Keep duplicate conversion
# samples with the same cumulative deposit and the outgoing branch's geometry.
function _join_amplitude_segments(segs, ns, status)
    count = sum(s -> length(s.sigma), segs)
    sigma, lnE2, lnP, phase = ntuple(_ -> Vector{Float64}(undef, count), 4)
    y, W, dep = map(rows -> Matrix{Float64}(undef, rows, count), (4, 3, ns))
    inkspace = Vector{Bool}(undef, count)
    run = zeros(ns)
    start = 1
    nmaslov = 0
    for s in segs
        n = length(s.sigma)
        cols = start:(start+n-1)
        sigma[cols] = s.sigma
        y[:, cols] = s.y
        W[:, cols] = s.W
        lnE2[cols] = s.lnE2
        lnP[cols] = s.lnP
        phase[cols] = s.phase
        inkspace[cols] = s.inkspace
        @views dep[:, cols] .= s.dep .+ run
        copyto!(run, view(dep, :, last(cols)))
        start += n
        nmaslov += s.nmaslov
    end
    return (; sigma, y, W, lnE2, lnP, phase, dep, inkspace, nmaslov, status)
end
