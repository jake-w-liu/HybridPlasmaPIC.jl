reader = read(joinpath(@__DIR__, "history.jl"), String)
include_string(
    Main,
    reader[1:first(findfirst("function run(T)", reader))-1],
    joinpath(@__DIR__, "history.jl"),
)
function repeat_reads(T)
    destination = joinpath(out, string(T))
    one = joinpath(destination, "one")
    two = joinpath(destination, "two")
    save = joinpath(destination, "paired-$mode")
    original = build(T, first(layouts), false)
    load_mpi_checkpoint!(original, two; repartition = true)
    saved = digest(original)
    @show T
    for trial = 0:49
        st = measure(() -> build(T, first(layouts), false), trial, :setup)
        measure(() -> load_mpi_checkpoint!(st, one; repartition = true), trial, :restore)
        measure(() -> step!(st, st.owners, h2), trial, :step)
        measure(() -> implicit_em_diagnostics(st), trial, :diagnostics)
        measure(() -> save_mpi_checkpoint(save, st), trial, :save)
        @test isequal(saved, digest(st))
        flush(stdout)
    end
end
@testset "Paired history $mode" begin
    @test ranks == 1
    repeat_reads(Float64)
    repeat_reads(Float32)
end
