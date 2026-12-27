include("stamp.jl")
using Serialization
const mode = ARGS[1]
const location = ARGS[2]
mode in ("write", "new", "legacy", "read") || error("Choose write, new, legacy or read")
const legacy = mode == "legacy" ? (; legacy_numbering = true) : (;)
const opposite = mode == "legacy" ? (;) : (; legacy_numbering = true)
const dt = 1 / 1024
const changes =
    (:mrgrid, :mrsource, :empgrid, :empone, :empohm, :sourcedgrid, :hybridgrid, :hybridheat)
base(T = Float64; fine = false) =
    CartesianAMRHierarchy((2, 2, 2), T.((2, 3, 1)), fine ? ((0, (1, 1, 1)),) : (); periodic = true)
# A separated neutral pair with nonzero drift for the self-consistent runs.
function pair()
    return [
        let
            p = ParticleSet{3,Float64}(1; q = Float64(q), m = 1.0)
            p.weight[1] = 1 / 4
            p.id[1] = q == 1 ? 1 : 2
            for d = 1:3
                p.x[d][1] = d == 1 ? (q == 1 ? 1 / 8 : 1.125) : 1 / 8
                p.v[d][1] = q * (d + 1) / 8
            end
            p
        end for q in (1, -1)
    ]
end
function state(which; saved = false, opts = legacy)
    fine = !(which in changes) || (saved && which in (:hybridgrid, :sourcedgrid, :hybridheat))
    mesh = base(; fine)
    t = AdaptiveYeeTopology(mesh; opts...)
    # Excite both fields on the coarse starting mesh as well as the refined one.
    e = Float64[e.axis == 2 ? cospi(e.lower[1]) * (e.upper[2] - e.lower[2]) : 0 for e in t.edges]
    b = Float64.(adaptive_yee_curl(t, e))
    @assert any(!iszero, e) && any(!iszero, b)
    if which === :vacuum
        return init!(AdaptiveMaxwellVacuum(t), e, b)
    elseif which === :weighted
        return init!(AdaptiveMaxwellVacuum(t; permittivity = 2), e, b)
    elseif which === :diagonal
        return init!(AdaptiveMaxwellVacuum(t; permittivity = (2, 3, 4)), e, b)
    elseif which in (:sourced, :sourcedgrid)
        return init!(
            AdaptiveMaxwellSourced(t; conductivity = 1 / 8),
            e,
            b,
            zeros(length(t.vertices)),
        )
    elseif which in (:mrgrid, :mrsource, :mr)
        return init!(
            AdaptiveMaxwellMultirate(t; dt, partitions = 2, sourced = which === :mrsource),
            e,
            b,
        )
    elseif which in (:empic, :empgrid, :empmr, :empone, :empohm)
        return AdaptiveYeeEMPIC(
            AdaptiveYeeCoupling(mesh; opts...),
            pair();
            magnetic = b,
            multirate_dt = which in (:empmr, :empgrid) ? dt : nothing,
            conductivity = which === :empohm ? 1 / 8 : nothing,
        )
    end
    ions = [(
        position = (0.1875, 0.125, 0.125),
        velocity = (0.0625, 0.125, -0.125),
        charge = 0.125,
        mass = 1.0,
    )]
    z = Float64[
        f.axis == 3 ? (f.upper[1] - f.lower[1]) * (f.upper[2] - f.lower[2]) : 0 for f in t.faces
    ]
    heat =
        which === :hybridheat ?
        (
            electron_heat = [1 + x[2] / 8 for x in mesh.lower],
            electron_diffusivity = (coefficient = (1, 1, 1), reconstruction = :limited_linear),
        ) : (;)
    return AdaptiveYeeHybridPIC(
        mesh,
        z,
        ions,
        AdaptiveYeePathIonDensity(4);
        dt,
        edge_atol = 1e-8,
        face_atol = 1e-8,
        position_atol = 1e-12,
        velocity_atol = 1e-12,
        max_iterations = 40,
        max_orbit_iterations = 40,
        ion_substeps = 2,
        heat...,
        opts...,
    )
end
function prepare(which, model)
    step!(model, dt)
    if which in changes
        regrid!(model, base(; fine = true))
    end
    if which in (:mrgrid, :mrsource)
        advance_maxwell_subcycles!(model, 1)
    end
end
advance(which, a) = which in (:mrgrid, :mrsource) ? advance_maxwell_subcycles!(a, 1) : step!(a, dt)
# Compare every field of each serialized struct, including arrays in receipts.
function same(a, b)
    typeof(a) === typeof(b) || return false
    if a isa AbstractArray
        return axes(a) == axes(b) && all(i -> same(a[i], b[i]), eachindex(a))
    elseif a isa NamedTuple || a isa Tuple
        return all(i -> same(a[i], b[i]), keys(a))
    elseif a isa Number ||
           a isa DataType ||
           a isa Symbol ||
           a isa String ||
           isnothing(a) ||
           isbitstype(typeof(a))
        return isequal(a, b)
    else
        return all(k -> same(getfield(a, k), getfield(b, k)), fieldnames(typeof(a)))
    end
end
function check(which)
    filename = joinpath(location, string(which))
    raw = filename * ".chk"
    archive = filename * ".arc"
    if mode in ("write", "new")
        init = @timed state(which)
        a = init.value
        prep = @timed prepare(which, a)
        save = @timed save_checkpoint(raw, a)
        archive_opts = a isa Union{AdaptiveYeeEMPIC,AdaptiveYeeHybridPIC} ? (; rng_seed = 1) : (;)
        pack = @timed archive_run(archive, a; archive_opts...)
        next = @timed advance(which, a)
        save_checkpoint(filename * ".after", a)
        println((;
            which,
            init_s = init.time,
            init_B = init.bytes,
            prep_s = prep.time,
            prep_B = prep.bytes,
            save_s = save.time,
            archive_s = pack.time,
            advance_s = next.time,
            advance_B = next.bytes,
            rss_B = Int(Sys.maxrss()),
        ))
    else
        before = deserialize(raw)
        after = deserialize(filename * ".after")
        b = state(which; saved = true, opts = opposite)
        original = H._checkpoint_state(b)
        for (loader, path) in ((load_checkpoint!, raw), (load_archive!, archive))
            msg = try
                loader(b, path)
                error("geometry mismatch accepted in $which")
            catch err
                err isa ArgumentError || rethrow()
                sprint(showerror, err)
            end
            requested = mode == "legacy"
            @assert occursin("legacy_numbering=$requested", msg)
            @assert same(original, H._checkpoint_state(b))
            fresh = state(which; saved = true)
            lr = @timed loader(fresh, path)
            @assert same(before, H._checkpoint_state(fresh))
            ar = @timed advance(which, fresh)
            @assert same(after, H._checkpoint_state(fresh))
            println((;
                which,
                loader,
                requested,
                read_s = lr.time,
                read_B = lr.bytes,
                advance_s = ar.time,
                advance_B = ar.bytes,
                rss_B = Int(Sys.maxrss()),
            ))
        end
    end
    flush(stdout)
end

cases =
    length(ARGS) > 2 ? Symbol.(ARGS[3:end]) :
    (
        :vacuum,
        :weighted,
        :diagonal,
        :sourced,
        :sourcedgrid,
        :mr,
        :mrgrid,
        :mrsource,
        :empic,
        :empmr,
        :empgrid,
        :hybrid,
        :hybridgrid,
        :empone,
        :empohm,
        :hybridheat,
    )
stamp(mode)
for which in cases
    check(which)
end
