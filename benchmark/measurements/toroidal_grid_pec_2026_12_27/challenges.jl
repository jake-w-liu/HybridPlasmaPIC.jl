# In-memory challenges in one throwaway process. The checkout is unchanged.
using HybridPlasmaPIC, LinearAlgebra, Random, Test

const H = HybridPlasmaPIC
const OPS = replace(read("src/fields/toroidal_grid_operators.jl", String), "\r\n" => "\n")
const FIRST = first(findfirst("function _tg_tangential_rows", OPS))
const LAST = first(findfirst("function _tg_magnetic", OPS)) - 1
const TRANSFER = OPS[FIRST:LAST]

function controls()
    g = ToroidalGrid(3.5, 1.25, 6, 11, 13)
    rng = Xoshiro(81)
    metrics = toroidal_metrics(g)
    field = [Tuple(randn(rng, 3)) for i in g.r, j in g.θ, k in g.φ]
    potential = H._tg_edges(g)
    for a in potential
        randn!(rng, view(a, 2:6, :, :))
    end
    flux = toroidal_curl(g, potential)
    current = H._tg_ampere(g, metrics, flux, 1.0)
    line = H._tg_integrals(g, field)
    curl = toroidal_curl(g, line)
    magnetic = sum(sum(f .* h .* c) for (f, h, c) in zip(flux, metrics.hodge, curl))
    plasma =
        sum(metrics.volume[I[1], I[2]] * dot(current[I], field[I]) for I in CartesianIndices(field))
    # A unit y impulse at the final cell tests extrapolation of the
    # outermost dual load. A reversed ghost changes this value.
    fill!(field, (0.0, 0.0, 0.0))
    field[end, :, :] .= Ref((0.0, 1.0, 0.0))
    line = H._tg_integrals(g, field)
    chord = 2sin(g.dφ / 2) * (g.R0 + 5g.dr * cos(g.dθ / 2))
    p = (5.5^2 - 4^2) / (5^2 - 4^2) * (5.5 / 5)
    expected = 0.5 + 1 / 40 + 3 * (1 - 1 / 20) * p / 4
    return abs(magnetic - plasma), abs(line[3][6, 1, 1] / chord - expected)
end

@testset "Virtual work and last-edge impulse discriminate three faults" begin
    for (label, source) in (
        ("reference", TRANSFER),
        ("missing correction", replace(TRANSFER, "legacy && return rows" => "true && return rows")),
        ("old transpose", replace(TRANSFER, "Val(true), legacy" => "Val(true), true")),
        ("even ghost", replace(TRANSFER, "-2 - (theta ? ghost" => "-2 + (theta ? ghost")),
    )
        if label != "reference"
            @test source != TRANSFER
            Base.include_string(H, source)
        end
        work, impulse = Base.invokelatest(controls)
        println(label, " virtual-work discrepancy ", work, " last-edge error ", impulse)
        @test (work < 1.0e-11) == (label != "old transpose")
        @test (impulse < 1.0e-13) == (label in ("reference", "old transpose"))
    end
end
