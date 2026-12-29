# Extend the five-step experiment without regeneration of the reference file.
driver = joinpath(@__DIR__, "cost.jl")
parts = split(read(driver, String), "function run_one(")
@assert length(parts) == 2
Base.include_string(@__MODULE__, first(parts), driver)
@assert experiment == "repeat"

function holdout(dir)
    reference = deserialize(joinpath(base, "warm_shaped"))
    raw = joinpath(dir, "state")
    for trial = 0:25
        st = AnnulusCost.setup("shaped")
        measure(() -> step!(st, st.owners, 1 / 4096), "holdout_shaped", "step", trial)
        save_checkpoint(raw, st)
        @assert identical(deserialize(raw), reference)
        flush(stdout)
    end
    println("All 26 states agree with the original file, peak ", Sys.maxrss())
    @assert Sys.maxrss() < 4 * 1024^3
end

mktempdir(holdout)
