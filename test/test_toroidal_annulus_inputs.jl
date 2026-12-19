module ToroidalAnnulusInputTests
using Test
using Printf
using HybridPlasmaPIC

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
import_text(text; keywords...) = read_toroidal_geqdsk(IOBuffer(text); keywords...)

@testset "G-EQDSK fields, units and frames" begin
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

@testset "G-EQDSK rejects damaged input" begin
    text = geqdsk(free_record; header = "free format 0 5 4")
    swap(old, new) = replace(text, old => new; count = 1)
    # Fortran drops the exponent letter when the exponent needs three digits.
    @test import_text(swap("2.875", "2.875-101")).F.values[1] == 2.875e-101
    for damaged in (
        "",
        "header without counts\n",
        swap("2.875", "NaN"),
        swap("2.875", "2.875  1.0"),
        swap("2.875", "1.0D-400"),
        text[1:(end÷2)],
        geqdsk(free_record; header = "free format 0 5 4", flux = (0.5, 0.5)),
    )
        @test_throws ArgumentError import_text(damaged)
    end
    negative = geqdsk(free_record; header = "free format 0 5 4", pressure = -PRESSURE)
    @test import_text(negative).F == import_text(text).F
    @test_throws ArgumentError import_text(negative; electron_pressure_scale = 1)
    for keywords in (
        (flux_units = :webers,),
        (poloidal_sign = 2,),
        (z_origin = :midplane,),
        (f_exterior = :linear,),
        (pressure_exterior = :edge_constant,),
        (electron_pressure_scale = 0,),
    )
        @test_throws ArgumentError import_text(text; keywords...)
    end
end

@testset "Rotating annulus load balances centrifugal force $T" for T in (Float32, Float64)
    mesh = ToroidalAnnulusGrid((3, 5, 5); R0 = 2, r_inner = 1 / 4, r_outer = 1 / 2, T)
    points = (mesh.n[1] - 1) * mesh.n[2] * mesh.n[3]
    q, m, Ti, Te, omega, reference = 2, 3, 1 / 16, 1 / 32, 1 / 8, 3 / 4
    cold = ParticleSet{3,T}(points; q, m)
    load_toroidal_annulus_cold!(cold, mesh; number_density = 1)
    hot = ParticleSet{3,T}(27 * points; q, m)
    hot.id .= UInt64.(eachindex(hot.id))
    pressure = load_toroidal_annulus_rotating!(
        hot,
        mesh;
        number_density = reference,
        ion_temperature = Ti,
        electron_temperature = Te,
        angular_velocity = omega,
    )
    # m Ω² R n = d/dR[(Ti + q Te) n] with n = reference at R0.
    density(R) = reference * exp(m * omega^2 * (R^2 - 4) / (2 * (Ti + q * Te)))
    tolerance = 32 * eps(T)
    @test hot.id == eachindex(hot.id)
    for point = 1:points
        markers = (27*(point-1)+1):(27*point)
        position = ntuple(d -> cold.x[d][point], 3)
        @test all(d -> all(==(position[d]), view(hot.x[d], markers)), 1:3)
        x, y, _ = Float64.(to_cartesian(mesh, position))
        weight = Float64.(view(hot.weight, markers))
        velocity = ntuple(c -> Float64.(view(hot.v[c], markers)), 3)
        number = sum(weight)
        @test number ≈ density(hypot(x, y)) * cold.weight[point] rtol = tolerance
        mean = ntuple(c -> sum(weight .* velocity[c]) / number, 3)
        @test all(isapprox.(mean, (-omega * y, omega * x, 0); atol = tolerance))
        for a = 1:3, b = a:3
            moment = sum(weight .* (velocity[a] .- mean[a]) .* (velocity[b] .- mean[b])) / number
            @test moment ≈ (a == b ? Ti / m : 0) atol = tolerance
        end
        # The three-node rule also carries the Gaussian fourth moment.
        fourth = sum(weight .* (velocity[3] .- mean[3]) .^ 4) / number
        @test fourth ≈ 3 * (Ti / m)^2 atol = tolerance
    end
    for I in CartesianIndices(pressure)
        @test pressure[I] ≈ q * Te * density(Float64(mesh.R[I[1], I[2]])) rtol = tolerance
    end
    before = map(copy, (hot.x..., hot.v..., hot.weight))
    for (Ti, Te) in ((0, Te), (Ti, -1))
        @test_throws ArgumentError load_toroidal_annulus_rotating!(
            hot,
            mesh;
            number_density = 1,
            ion_temperature = Ti,
            electron_temperature = Te,
        )
    end
    @test isequal((hot.x..., hot.v..., hot.weight), before)
end
end
