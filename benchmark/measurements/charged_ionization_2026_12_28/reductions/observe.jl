# Re-evaluate only the two reductions. No plasma solver is loaded here.
using SHA, Test
function field_modes(E, M, A)
    F = 2 * sum(j -> E[j] * sinpi(2 * (j - 1) / M), 1:M) / (A * M)
    W = 2 * sum(abs2, E) / (M * A^2)
    return F, W
end

function observed(root, n)
    table = readlines(joinpath(root, n))
    cols = split(first(table), ',')
    @test cols[2:4] == ["M", "inverse_h", "A"]
    @test cols[[7, 11]] == ["F", "W"]
    return map(table[2:end]) do line
        r = split(line, ',')
        return parse(Int, r[2]), parse(Float64, r[4]), parse(Float64, r[7]), parse(Float64, r[11])
    end
end

@testset "Fixed field input" begin
    trace, directory = ARGS
    digest = bytes2hex(sha256(read(trace)))
    @show VERSION Base.JLOptions().opt_level digest
    @test digest == "e3b46f1ddfe82c5b70dc4d9e57543a4f62a39aac1bb998ba3a60ca1295fa0a33"
    rows = observed(directory, "wave.csv")
    @test length(rows) == 512
    worst = zeros(BigFloat, 2)
    open(trace) do io
        for (m, a, f, w) in rows
            @test read(io, Int64) == m
            e = read!(io, zeros(m))
            @test isequal(field_modes(e, m, a), (f, w))
            z = field_modes(BigFloat.(e), BigInt(m), BigFloat(a))
            worst[1] = max(worst[1], abs(z[1] - f))
            worst[2] = max(worst[2], abs(z[2] - w))
        end
        @test eof(io)
    end
    @show precision(BigFloat) Float64.(worst)
end
