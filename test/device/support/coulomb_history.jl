# Each species has one marker, in different cells. No self pair can occur,
# and even if both markers moved into one cell there could be only one cross pair.
function check_coulomb_history(replace!, st, phase)
    saved = snapshot(st)
    @test iszero(phase.total_pair_events) && iszero(phase.cross.total_pair_events)
    # First forge the closing count, then only the count on earlier intervals.
    current = st.step == 1
    self = (; phase..., pair_events = current ? 1 : 0, total_pair_events = 1)
    cross = (; phase.cross..., pair_events = current ? 2 : 0, total_pair_events = 2)
    for (label, bad) in (("self", self), ("cross", (; phase..., cross)))
        message = "$label Coulomb counts exceed the population bound"
        replace!(bad)
        try
            @test_throws message step!(st)
            @test_throws message snapshot(st)
        finally
            replace!(phase)
        end
        @test isequal(snapshot(st), saved)
        mktempdir() do dir
            file = joinpath(dir, "raw")
            source = (; saved.coulomb_source..., phase = bad)
            serialize(file, (; saved..., coulomb_source = source))
            @test_throws message load_checkpoint!(st, file)
            @test isequal(snapshot(st), saved)
        end
    end
end
