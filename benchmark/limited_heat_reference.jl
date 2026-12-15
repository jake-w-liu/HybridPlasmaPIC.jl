# julia --startup-file=no --threads=1 --project=. benchmark/limited_heat_reference.jl
module LimitedHeatReference
using HybridPlasmaPIC
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# Unit density, gamma = 2, theta = x + y and B = (1, sign, sin(theta)).
# B is divergence free. Projecting K onto (1,1,0) gives the scalar
# mobility below, including the cross term and magnetic regularization.
function continuum(turn, direction, spitzer)
    z, c = sincospi(2 * turn)
    p, dp, ddp = 1 + c / 8, -z / 8, -c / 8
    a = 0.75 * (2 + (1 + direction)^2)
    k = 0.5 + a / (3 + z^2)
    dk = -2 * a * z * c / (3 + z^2)^2
    factor = spitzer ? (p / 2)^2.5 : 1.0
    df = spitzer ? 2.5 * factor * dp / p : 0.0
    rate = factor * (k * ddp + dk * dp) + df * k * dp
    return (; p, z, rate, production = factor * k * (dp / p)^2)
end

function spatial(n, direction, spitzer)
    g = FourierGrid((n, n), (2π, 2π))
    # Require the peak demand to stay below one billionth of the cap.
    law = JointFaceFluxLimitedConductingElectrons(
        2.0;
        kappa_parallel = 1.0,
        kappa_perpendicular = 0.25,
        electron_mass = 1.0,
        alpha = 2.0^40,
        reference_temperature = spitzer ? 2.0 : nothing,
    )
    phase = [continuum(j / n, direction, spitzer) for j = 0:(n-1)]
    wave = [phase[1+mod(i + j - 2, n)] for i = 1:n, j = 1:n]
    pe = map(w -> w.p, wave)
    field = (ones(g.n), fill(Float64(direction), g.n), map(w -> w.z, wave))
    work = H._conduction_storage(g, law)
    # Extract the spatial source from one exact Euler row. A full subcycle
    # of twice this duration has transport number 2/pi^2 on every mesh.
    h = one(Q) / (8 * n^2)
    peak = H._face_conduction_euler!(
        work.first,
        pe,
        ones(g.n),
        work,
        map(Q, g.dx),
        law,
        field,
        Q(law.α)^2,
        h,
        Float64,
    )
    @assert 0 < peak < 1 // 10^18
    @assert all(>(0), work.first) && sum(work.first) == sum(Q, pe)
    rate = map((p, q) -> Float64((q - Q(p)) / h), pe, work.first)
    target = map(w -> w.rate, wave)
    source = maximum(abs, rate .- target) / maximum(abs, target)
    # Integration by parts gives the positive quadratic form grad p · K grad p / p².
    integral(m) = sum([continuum(j / m, direction, spitzer).production for j = 1:m]) / m
    exact = integral(512)
    @assert abs(integral(256) - exact) < 32eps(exact)
    production = sum(rate ./ pe) / n^2
    @assert production > 0
    entropy = abs(production / exact - 1)
    println((; n, direction, spitzer, source, entropy, production, peak = Float64(peak)))
    return (; source, entropy)
end

const DT = 1 / 256
function checkerboard(spitzer)
    g = FourierGrid((2, 2), (1.0, 1.0))
    closure = JointFaceFluxLimitedConductingElectrons(
        2.0;
        kappa_parallel = 1.0,
        kappa_perpendicular = 0.5,
        electron_mass = 1.0,
        alpha = spitzer ? 1 / 32 : 1.0,
        reference_temperature = spitzer ? 4.0 : nothing,
    )
    ions = ParticleSet{2,Float64}(4)
    ions.x[1] .= (0.0, 0.5, 0.0, 0.5)
    ions.x[2] .= (0.0, 0.0, 0.5, 0.5)
    fill!(ions.weight, 0.25)
    st = HybridStepper(g, HybridModel(closure; nfloor = 0.5), NGP(), 4)
    fill!(st.fields.B[1], 1.0)
    st.fields.pe .= [1.0 0.0; 0.0 1.0]
    init!(st, ions)
    @assert all(isone, st.fields.n)
    return st, ions
end

# Every axis has two distinct faces to the opposite temperature. At B = ex,
# Kxx = 1 and Kyy = 3/4, so the outgoing vector is (4,3) times one scalar.
# With only DC and Nyquist modes the spectral force and advection vanish.
function half_map(pair, spitzer)
    coeff(t) = spitzer ? (t / 4)^2.5 : 1.0
    function stage(temperatures)
        hot, cold = temperatures
        factor = if iszero(cold)
            coeff(hot)
        else
            2 * hot * cold * (coeff(hot) + coeff(cold)) / (hot + cold)^2
        end
        q = factor * (hot - cold)
        cap = (spitzer ? 1 / 32 : 1.0) * hot^1.5
        amount = (DT / 2) * 14q * cap / (cap + 5q)
        return hot - amount, cold + amount
    end
    return map((a, b) -> (a + b) / 2, pair, stage(stage(pair)))
end

function snapshot(st, ions)
    return (
        copy(st.fields.pe),
        map(copy, st.fields.E),
        map(copy, st.fields.B),
        map(copy, st.pressure_work.Eforce),
        map(copy, ions.x),
        map(copy, ions.v),
        face_flux_conduction_diagnostics(st),
    )
end

function cold_front(spitzer)
    st, ions = checkerboard(spitzer)
    middle = half_map((1.0, 0.0), spitzer)
    hot, cold = half_map(middle, spitzer)
    step!(st, ions, DT)
    @assert all(v -> all(iszero, v), ions.v)
    error_p = maximum(abs, st.fields.pe .- [hot cold; cold hot])
    @assert error_p < 16eps(Float64)
    receipt = face_flux_conduction_diagnostics(st).last
    @assert receipt.maps == 2 && receipt.warmed_cells == 2
    @assert receipt.cold_to_positive_maps == receipt.finite_entropy_maps == 1
    @assert receipt.max_cap_fraction_squared == 25 // 36
    @assert receipt.storage_energy == (sum(Q, st.fields.pe) - 2) / 4
    lo, hi = receipt.finite_entropy_bounds
    @assert 0 < lo <= hi
    entropy = log(hot * cold / prod(middle)) / 2
    @assert max(abs(Float64(lo) - entropy), abs(Float64(hi) - entropy)) < 128eps(Float64)

    saved = snapshot(st, ions)
    try
        step!(st, ions, 2DT)
        error("accepted equality in the strict transport bound")
    catch err
        err isa ArgumentError && occursin("strict positive transport bound", err.msg) || rethrow()
    end
    @assert isequal(snapshot(st, ions), saved)
    restored, particles = checkerboard(spitzer)
    mktempdir() do dir
        path = joinpath(dir, "cold.bin")
        save_checkpoint(path, st, ions)
        load_checkpoint!(restored, particles, path)
    end
    @assert isequal(snapshot(restored, particles), saved)
    step!(st, ions, DT)
    step!(restored, particles, DT)
    @assert isequal(snapshot(st, ions), snapshot(restored, particles))
    println((; spitzer, hot, cold, error_p, entropy, cap = receipt.max_cap_fraction_squared))
end

for (direction, spitzer) in ((1, false), (-1, true))
    coarse = spatial(16, direction, spitzer)
    for n in (32, 64)
        fine = spatial(n, direction, spitzer)
        order = map((a, b) -> log2(a / b), coarse, fine)
        println((; n, direction, spitzer, order))
        @assert all(p -> abs(p - 2) < 0.25, order)
        coarse = fine
    end
    @assert maximum(coarse) < 0.01
    cold_front(spitzer)
end
end
