include("support.jl")
function live_issuer()
    n = (4, 5)
    for law in ((; pair_supply = pairlaw), (; photoionization = photolaw)),
        mode in (:decrease, :increase)

        create() =
            init!(setup(n, Float32, CIC(); rows = seed_rows(n, Float32; counts = (1, 1)), law...))
        reference = create()
        current = create()
        s0 = snapshot(current)
        @assert isequal(s0, snapshot(reference))
        p = current.pair_supply
        current.pair_supply = (; p..., initial_max_id = UInt64(mode == :decrease ? 0 : 3))
        caught = try
            step!(current)
            nothing
        catch e
            e
        end
        ids = vcat(map(p -> Array(p.id), current.species)...)
        validation = try
            snapshot(current)
            nothing
        catch e
            e
        end
        println((;
            law = only(keys(law)),
            mode,
            caught,
            validation,
            ids,
            unique = allunique(ids),
            current.step,
        ))
        if caught !== nothing
            current.pair_supply = p
            @assert isequal(s0, snapshot(current))
            @assert isequal(snapshot(step!(current)), snapshot(step!(reference)))
        end
    end
end
live_issuer()
