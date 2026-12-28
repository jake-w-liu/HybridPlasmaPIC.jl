# Repeat the flagged D3 reads in alternating order, restoring
# the same two files from each corresponding writer.
const path = joinpath(@__DIR__, "transport.jl")
source = read(path, String)
Base.include_string(@__MODULE__, first(split(source, "operation, directory = ARGS")), path)
root = only(ARGS)

function trials(loader, suffix)
    n = (16, 8, 8)
    files = [joinpath(root, "3-$policy" * suffix) for policy in (nothing, :compensated)]
    expected = [
        first(deserialize(joinpath(root, "3-$policy.expected"))) for
        policy in (nothing, :compensated)
    ]
    targets = [make(n, 1, policy) for policy in (nothing, :compensated)]
    samples = [Float64[], Float64[]]
    bytes = [Int[], Int[]]
    for i = 0:31, j in (iseven(i) ? (1, 2) : (2, 1))
        t = @timed loader(targets[j], files[j])
        if i == 0 || i == 31
            @test isequal(snapshot(targets[j]), expected[j])
        end
        iszero(i) && continue
        push!(samples[j], 1e3 * t.time)
        push!(bytes[j], t.bytes)
    end
    med = map(x -> sort(x)[16], samples)
    println((;
        suffix,
        med,
        ratio = med[2] / med[1],
        bytes = map(minimum, bytes),
        samples,
        peak = Sys.maxrss(),
    ))
    flush(stdout)
end

@testset "Repeated three-dimensional restore" begin
    trials(load_checkpoint!, "")
    trials(load_archive!, ".run")
end
