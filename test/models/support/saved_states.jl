# Damage saved states at one place to test each check of the loader.
struct Put
    new::Any
    path::Tuple
end
# Put another value at one place. A function is applied to the old value. Field names and vector
# indices lead to the place.
put(new, path...) = Put(new, path)
raise(x) = x + 1
lower(x) = x - 1

function (change::Put)(x, depth = 1)
    new, path = change.new, change.path
    depth > nfields(path) && return new isa Function ? new(x) : new
    key = getfield(path, depth)
    if x isa Vector
        y = copy(x)
        y[key] = change(x[key], depth + 1)
        return y
    end
    names, fields = fieldnames(typeof(x)), []
    for name in names
        old = getfield(x, name)
        push!(fields, name == key ? change(old, depth + 1) : old)
    end
    x isa Tuple && return Tuple(fields)
    return x isa NamedTuple ? NamedTuple{names}(Tuple(fields)) : typeof(x)(fields...)
end

# A restart replaces the particles of the model, whatever their number and values. Only a new
# start can take others.
function check_stale_particles(st, species)
    saved, others = H._checkpoint_state(st, species), deepcopy(species)
    grow!(ps) = foreach(a -> push!(a, a[1]), H._sce_particle_arrays(ps))
    @test_throws "changed; call init!" H._restore_checkpoint_state!(st, others, saved)
    grow!(others[1])
    step!(init!(st, others), others, 0)
    @test_throws "changed; call init!" step!(st, species, 0)
    init!(st, species)
    grow!(species[1])
    species[1].weight .= NaN
    H._restore_checkpoint_state!(st, species, saved)
    @test isempty(differences(contents(H._checkpoint_state(st, species)), contents(saved)))
end

# While one call uses the model, every other call must fail.
function check_busy(st, species, operations...)
    st._busy[], path = true, tempname()
    for operation in (
        () -> init!(st, species),
        () -> step!(st, species, 1 / 4),
        () -> composite_electrostatic_diagnostics(st, species),
        () -> patch_electric_field(st, 1),
        () -> save_checkpoint(path, st, species),
        () -> archive_run(path, st, species; rng_seed = 1),
        () -> load_checkpoint!(st, species, path),
        () -> load_archive!(st, species, path),
        () -> H._checkpoint_state(st, species),
        () -> H._restore_checkpoint_state!(st, species, nothing),
        operations...,
    )
        @test_throws "already has an active operation" operation()
    end
end
