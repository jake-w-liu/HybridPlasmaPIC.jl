failed = false
for (name, file) in ((:SplitStudy, "tree.jl"), (:PulseStudy, "pulse.jl"), (:Main, "suite.jl"))
    sandbox = name === :Main ? Main : @eval(Main, module $name end)
    try
        Base.include(sandbox, joinpath(@__DIR__, file))
    catch e
        global failed = true
        @error "Verification failed" exception = (e, catch_backtrace())
    end
    println((; name, failed, rss = Int(Sys.maxrss())))
    flush(stdout)
end
failed && error("An earlier check failed")
