# The reader of G-EQDSK files, the usual exchange format of tokamak equilibria.
using HybridPlasmaPIC, Printf, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const NR, NZ = 5, 4
const FLUX = [(i - 1) / 4 + (j - 1) / 8 for i = 1:NR, j = 1:NZ]
const F_VALUES = [3 - i / 8 for i = 1:NR]
const PRESSURE = [2.0^(5 - i) for i = 1:NR]

# The format's 5E16.9 statement leaves no blank before a negative value.
fixed_record(row) = join(@sprintf("%16.9E", x) for x in row)
free_record(row) = " " * join((replace(string(Float64(x)), 'e' => 'D') for x in row), "  ")

# Follow the published order: 20 header reals, F, pressure, FF', p', psi with
# the radial index fastest, and q.
function geqdsk(record; header, flux = (0.25, 1.0), pressure = PRESSURE, psi = FLUX)
    axis, boundary = flux
    z_axis = 0.125
    geometry = (
        (2.0, 1.5, 2.5, 1.5, 0.25),
        (2.5, z_axis, axis, boundary, 2.0),
        (-1.0e6, axis, 0.0, 2.5, 0.0),
        (z_axis, 0.0, boundary, 0.0, 0.0),
    )
    blocks = (F_VALUES, pressure, fill(-7.0, NR), fill(-8.0, NR), vec(psi), fill(9.0, NR))
    rows = Any[geometry...]
    for block in blocks
        append!(rows, Iterators.partition(block, 5))
    end
    return join((header, record.(rows)...), "\n") * "\n"
end

const FIXED_HEADER = rpad("  EFIT-LIKE 2026 SHOT 12345 TIME 1000MS", 48) * "   0   5   4"
import_text(text; options...) = read_toroidal_geqdsk(IOBuffer(text); options...)

@testset "Fields, units and orientation" begin
    text = geqdsk(fixed_record; header = FIXED_HEADER)
    @test occursin("E+00-", text)
    table = import_text(text)
    @test table.R == [1.5, 2.0, 2.5, 3.0, 3.5]
    @test table.Z == [-0.5, 0.0, 0.5, 1.0]
    @test table.psi == FLUX
    @test table.F.psi == range(0.25, 1.0; length = NR)
    @test table.F.values == F_VALUES
    @test !haskey(table, :pressure)

    free = geqdsk(free_record; header = "free format 0 5 4")
    @test import_text(free) == table
    mktemp() do path, io
        write(io, text)
        close(io)
        @test read_toroidal_geqdsk(path) == table
    end

    # Total flux in the opposite orientation, and heights from the magnetic axis.
    turned = import_text(
        text;
        flux_units = :total,
        poloidal_sign = -1,
        toroidal_sign = -1,
        z_origin = :magnetic_axis,
    )
    @test turned.psi ≈ -FLUX ./ (2pi) rtol = 4eps()
    @test turned.F.psi ≈ -table.F.psi ./ (2pi) rtol = 4eps()
    @test turned.F.values == -F_VALUES
    @test turned.Z == table.Z .- 0.125

    # The corner flux lies outside the plasma boundary in either direction.
    for sign in (1, -1)
        extended = import_text(
            text;
            poloidal_sign = sign,
            f_exterior = :edge_constant,
            electron_pressure_scale = 1 / 4,
            pressure_exterior = :edge_constant,
        )
        corner = sign * maximum(FLUX)
        @test last(extended.F.psi) == last(extended.pressure.psi) == corner
        @test extended.F.values == [F_VALUES; last(F_VALUES)]
        @test extended.pressure.values == [PRESSURE; last(PRESSURE)] ./ 4
    end
    inner = import_text(text; electron_pressure_scale = 2)
    @test inner.pressure.psi == table.F.psi && inner.pressure.values == 2 .* PRESSURE
end

@testset "Damaged files and unknown options are refused" begin
    free(; options...) = geqdsk(free_record; header = "free format 0 5 4", options...)
    text = free()
    swap(old, new) = replace(text, old => new; count = 1)
    # Fortran drops the letter of an exponent with three digits.
    @test import_text(swap("2.875", "2.875-101")).F.values[1] == 2.875e-101
    # The pressure is read only on request.
    negative = free(; pressure = -PRESSURE)
    @test import_text(negative).F == import_text(text).F
    damaged(message, text; options...) = message => () -> import_text(text; options...)
    refused(message; options...) = damaged(message, text; options...)
    check_inputs(
        damaged("empty G-EQDSK input", ""),
        damaged("needs R and Z sample counts", "header\n"),
        damaged("needs integer R and Z sample counts", "header without counts\n"),
        damaged("at least two samples per spatial axis", swap("0 5 4", "0 5 1")),
        damaged("invalid G-EQDSK numeric field in F", swap("2.875", "NaN")),
        damaged("invalid G-EQDSK numeric field in F", swap("2.875", "1.0D-400")),
        damaged("extra G-EQDSK numeric fields in F", swap("2.875", "2.875  1.0")),
        damaged("incomplete G-EQDSK", text[1:(end÷2)]),
        damaged("positive box widths", swap("2.0", "-2.0")),
        damaged("magnetic-axis and boundary flux must differ", free(; flux = (0.5, 0.5))),
        damaged("samples must be nonnegative", negative; electron_pressure_scale = 1),
        refused("flux_units must be"; flux_units = :webers),
        refused("signs must be"; poloidal_sign = 2),
        refused("signs must be"; toroidal_sign = 0),
        refused("z_origin must be"; z_origin = :midplane),
        refused("vertical origin"; z_origin = Inf),
        refused("f_exterior must be"; f_exterior = :linear),
        refused("pressure_exterior must be"; pressure_exterior = :linear),
        refused("requires electron_pressure_scale"; pressure_exterior = :edge_constant),
        refused("pressure scale must be positive"; electron_pressure_scale = 0),
    )
end
