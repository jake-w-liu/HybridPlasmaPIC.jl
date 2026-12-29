using HybridPlasmaPIC, Random, Test, Statistics
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
# Clone only validation and outer restore under different names. The native
# inner restore and the complete detached histories are the same in both runs.
function prior()
    c = replace(
        read(
            joinpath(ENV["REACTION_PRIOR"], "src", "io", "ionizing_electrostatic_checkpoint.jl"),
            String,
        ),
        "\r\n" => "\n",
    )
    i = replace(
        read(
            joinpath(ENV["REACTION_PRIOR"], "src", "io", "ionizing_es_impact_recoil_checkpoint.jl"),
            String,
        ),
        "\r\n" => "\n",
    )
    src = c * "\n" * i
    names = [
        "_ionizing_es_replay_impact",
        "_ionizing_es_check_impact_stock",
        "_ionizing_es_check_earlier_births",
        "_validate_ionizing_es_checkpoint",
        "_validate_ionizing_es_source_checkpoint",
        "_validate_checkpoint_state",
        "_restore_checkpoint_state!",
    ]
    for name in names
        body = match(Regex("^function " * name * "\\(.*?^end\$", "ms"), src).match
        for target in names
            body = replace(body, target * "(" => "_prior" * target * "(")
        end
        body = replace(
            body,
            "_prior_validate_checkpoint_state(s.inner, st.inner)" => "_validate_checkpoint_state(s.inner, st.inner)",
            "_prior_restore_checkpoint_state!(st.inner, st.species, saved.inner)" => "_restore_checkpoint_state!(st.inner, st.species, saved.inner)",
        )
        Base.include_string(H, body, "prior.jl")
    end
end
prior()
src = read(joinpath(@__DIR__, "proof.jl"), String)
Base.include_string(
    @__MODULE__,
    "function impact(" * first(split(last(split(src, "function impact(")), "function tamper(")),
)
function pair(n)
    x = impact(Float64, :rest, n)
    state = H._checkpoint_state(x...)
    old = () -> H._prior_restore_checkpoint_state!(x..., state)
    new = () -> H._restore_checkpoint_state!(x..., state)
    old()
    @test isequal(H._checkpoint_state(x...), state)
    new()
    @test isequal(H._checkpoint_state(x...), state)
    a, b = Float64[], Float64[]
    for i = 1:37
        oldfirst = isodd(i)
        f, g = oldfirst ? (old, new) : (new, old)
        firstmean = @elapsed for _ = 1:9
            f()
        end
        secondmean = @elapsed for _ = 1:9
            g()
        end
        i < 3 && continue
        println((; n, i, oldfirst, firstmean, secondmean))
        push!(a, (oldfirst ? firstmean : secondmean) / 9)
        push!(b, (oldfirst ? secondmean : firstmean) / 9)
    end
    println((;
        n,
        old = median(a),
        new = median(b),
        ratio = median(b ./ a),
        before = @allocated(old()),
        after = @allocated(new())
    ))
end
pair(128)
pair(2048)
Base.include(@__MODULE__, joinpath(@__DIR__, "joint.jl"))
