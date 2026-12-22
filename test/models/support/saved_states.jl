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

# Each damaged state must be refused, and the model must keep its own. The model stands alone or
# in a tuple with its particles.
function check_damage(run, cases...)
    run = run isa Tuple ? run : (run,)
    saved = H._checkpoint_state(run...)
    for (message, change) in cases
        @test_throws message H._restore_checkpoint_state!(run..., change(saved))
    end
    @test isempty(differences(contents(H._checkpoint_state(run...)), contents(saved)))
end

# Load the state of a model that owns its particles into a fresh one. Both must then agree, also
# after another advance.
function check_reload(fresh, model, advance!)
    restored = fresh()
    H._restore_checkpoint_state!(restored, H._checkpoint_state(model))
    @test isempty(differences(saved_state(restored), saved_state(model)))
    foreach(advance!, (restored, model))
    @test isempty(differences(saved_state(restored), saved_state(model)))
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

# While one call uses the model, every other call must fail. Except for a new start and a
# restart, the calls must also notice a changed particle.
function check_calls(st, species, operations...)
    path = tempname()
    operations = (
        () -> step!(st, species, 1 / 4),
        () -> composite_electrostatic_diagnostics(st, species),
        () -> patch_electric_field(st, 1),
        () -> save_checkpoint(path, st, species),
        () -> archive_run(path, st, species; rng_seed = 1),
        () -> H._checkpoint_state(st, species),
        operations...,
    )
    st._busy[] = true
    for operation in (
        () -> init!(st, species),
        () -> load_checkpoint!(st, species, path),
        () -> load_archive!(st, species, path),
        () -> H._restore_checkpoint_state!(st, species, nothing),
        operations...,
    )
        @test_throws "already has an active operation" operation()
    end
    st._busy[] = false
    species[1].weight[1] += 1
    for operation in operations
        @test_throws "changed; call init!" operation()
    end
    species[1].weight[1] -= 1
end

# The kinds of files of the adaptive model from version 2 on. Nothing writes version 10.
const KINDS = split("""
    biased neumann corner_biased dielectric flux_neumann profiled_flux_neumann
    orthotropic_dielectric tensor_dielectric neumann_transition neumann_series
    electrode_transition boundary_series dielectric_transition dielectric_series
    coupled_profile_series vacuum_dielectric_profile_series corner_profile_series
    witnessed_regrid harmonic profiled_harmonic programmed_electrode""")
kind(version) = Symbol(KINDS[version-1], :_adaptive_composite_es)
format(st) = H._ace_checkpoint_version(st), H._ace_checkpoint_kind(st)
