# Adaptive electrostatic particles while the mesh, the voltages, the flux through insulated
# walls and the material change between the steps.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const GROUNDED, INSULATED = (:grounded, :grounded), (:insulated, :insulated)
const PLATES = (:grounded, :insulated)

# All particles stay in the quarter [0, 1/2]² of the box [0, 2]². Voltages on the walls give the
# potential c x y + γ x, and the flux through insulated walls gives the displacement
# d - b (y, x). Between two plates, the flux d₂ gives the fan below on the base mesh of four
# cells. Only the grounded box holds charges. With s = Σ Q x y, they add g s x y / ε. The base
# mesh has one free vertex with the stiffness 8/3, so that g = 3/8. If the cell at the origin
# is split, its center and the center of the box have the stiffness [8/3 -2/3; -2/3 17/6], and
# g is 16 times the first element of the inverse, which is 51/8.
const START = (; walls = GROUNDED, c = 0.0, γ = 0.0, b = 0.0, d = [0.0, 0.0], ε = 1.0, g = 3 / 8)

function outer(now, (x, y))
    fan = 3 / 4 * now.d[2] * [sign(x - 1) * (1 - y), 1 - abs(x - 1)]
    flux = now.walls == PLATES ? fan : now.d
    return now.ε \ (flux - now.b * [y, x]) - now.c * [y, x] - [now.γ, 0]
end
field(now, s, (x, y)) = outer(now, (x, y)) - now.ε \ (now.g * s * [y, x])
voltage(now, (x, y)) = now.c * x * y + now.γ * x

# Integral of E δ E' over the box. Gauss's rule with two points per cell is exact. The fields
# of the charges and of the walls are orthogonal.
function pairing(now, next, δ, s)
    points = [i + 1 / 2 + t for i = 0:1 for t in (-1, 1) ./ sqrt(12)]
    walls = sum(outer(now, (x, y))' * δ * outer(next, (x, y)) for x in points, y in points) / 4
    return s == 0 ? walls : walls + δ * now.g * s^2 / (now.ε * next.ε)
end
energy(now, s) = pairing(now, now, now.ε, s) / 2
# Work of the material and of the walls while the particles rest.
function works(now, next, s)
    material = -pairing(now, next, next.ε - now.ε, s) / 2
    return [material, energy(next, s) - energy(now, s) - material]
end

function pair(now)
    species = [ParticleSet{2,Float64}(1; q = 1, m = 2), ParticleSet{2,Float64}(1; q = -2, m = 4)]
    starts = (4, 0.25, 0.3, 0.4, -0.3), (1 / 2, 0.3, 0.2, -0.5, 0.2)
    for (ps, (w, start...)) in zip(species, starts)
        foreach((a, value) -> a[1] = value, (ps.x..., ps.v[1:2]...), start)
        ps.weight[1] = now.walls == GROUNDED ? w : 0
    end
    return species
end
function corners(now)
    now.walls == PLATES && return (0.0, 2now.γ, 0.0, 2now.γ)
    return now.c == 0 ? nothing : (0.0, 0.0, 0.0, 4now.c)
end
function flux(now)
    b, (d, e) = 2now.b, now.d
    return ((-d, b - d), (d, d - b)), ((-e, b - e), (e, e - b))
end
function box(now, cell = (2, 2))
    split = now.walls == PLATES ? () : ((0, cell),)
    return CartesianAMRHierarchy((2, 2), (2.0, 2.0), split; neumann = now.walls .== :insulated)
end
# A program gives c for the steps at which the voltage changes.
function model(now, program = Dict())
    steps = sort!(collect(keys(program)))
    profiles = [(0.0, 0.0, 0.0, 4program[n]) for n in steps]
    electrodes = if isempty(program)
        slope = now.walls == GROUNDED ? now.γ : 0.0
        (; electrode_corners = corners(now), electrode_gradient = (slope, 0.0))
    else
        (; electrode_program = (; steps, corners = profiles))
    end
    options = (; rtol = 1e-13, neumann_flux = flux(now), permittivity = now.ε, electrodes...)
    clouds, species = YeeTriangularCloud.((1 / 16, 1 / 8)), pair(now)
    st = AdaptiveCompositeElectrostaticPIC(box(now), species; clouds, options...)
    return init!(st, species), species
end
function change!(st, species, next, names)
    names == (:ε,) && return set_dielectric_permittivity!(st, species, next.ε)
    names == (:c,) && return set_electrode_corners!(st, species, corners(next))
    names in ((:d,), (:b,)) && return set_neumann_flux!(st, species, flux(next))
    profiles = flux(next), corners(next)
    return set_electrostatic_boundary_profiles!(st, species, profiles...; permittivity = next.ε)
end

near(a, b) = all(<(1e-11), abs.(a .- b))
const COST, COUNT = Dict{String,Float64}(), Dict{String,Int}()
function table(title, cost, count, rows)
    total, methods = sum(values(cost); init = 0.0), sum(values(count); init = 0)
    println("[compile] $title: $(round(total / 1000; digits = 1)) s in $methods methods")
    for name in first(sort!(collect(keys(cost)); by = k -> -cost[k]), rows)
        println("[compile] $(lpad(round(Int, cost[name]), 7)) ms $(lpad(count[name], 4))  $name")
    end
end
function follow(arguments...; options...)
    path, result = tempname(), nothing
    open(path, "w") do io
        redirect_stderr(() -> (result = Base.@trace_compile advance(arguments...; options...)), io)
    end
    cost, count = Dict{String,Float64}(), Dict{String,Int}()
    for line in eachline(path)
        hit = match(r"#= *([0-9.]+) ms =# precompile\(Tuple\{(.*)", line)
        hit === nothing && continue
        kind = hit[2]
        inner = match(r"^typeof\(Core.kwcall\), .*?, (typeof\([^)]*\))", kind)
        name = inner === nothing ? first(split(kind, ", ")) : "kw " * inner[1]
        ms = parse(Float64, hit[1])
        short = replace(kind, "HybridPlasmaPIC." => "", "Rational{Base.GMP.BigInt}" => "Q")
        ms > 400 && println("[compile] slow $(round(Int, ms)) ms ", first(short, 700))
        for (c, n) in ((cost, count), (COST, COUNT))
            c[name], n[name] = get(c, name, 0.0) + ms, get(n, name, 0) + 1
        end
    end
    table(string(arguments), cost, count, 25)
    return result
end
const CHANGES = (:electrode, :material, :profile, :boundary, :neumann)
const WORKS = (:material_work, :electrode_work, :neumann_work, :residual_work)

# Check the model against the exact motion and work after each operation, and go on with a
# restart of it. Return the profiles and the saved state after each operation.
function advance(start, operations...; program = Dict())
    now, h, states = merge(START, start), 1 / 16, []
    st, species = model(now, program)
    X, V, rates = [[0.25, 0.3], [0.3, 0.2]], [[0.4, -0.3], [-0.5, 0.2]], [1 / 2, -1 / 2]
    Q = now.walls == GROUNDED ? [4, -1] : [0, 0]
    moment() = sum(Q .* prod.(X))
    outside() = sum(Q .* voltage.(Ref(now), X))
    function kick!()
        s = moment()
        foreach((v, x, rate) -> v .+= h / 2 * rate * field(now, s, x), V, X, rates)
    end
    steps, changes, last, path, mesh, exchange = 0, 0, 0.0, 0.0, 0.0, zeros(4)
    for operation in operations
        next = now
        if operation == :step
            last = outside()
            kick!()
            foreach((x, v) -> x .+= h * v, X, V)
            kick!()
            last -= outside()
            path, steps = path + last, steps + 1
            step!(st, species, h)
            next = merge(now, (; c = get(program, steps, now.c)))
        elseif operation isa Symbol
            next = merge(now, (; g = operation == :split ? 51 / 8 : 3 / 8))
            mesh += energy(next, moment()) - energy(now, moment())
            regrid!(st, species, box(now, operation == :split ? (1, 1) : (2, 2)))
        else
            next = merge(now, operation)
            # The second call finds nothing to change.
            foreach(_ -> change!(st, species, next, keys(operation)), 1:2)
        end
        if operation isa NamedTuple || next.c != now.c
            free = (; c = 0.0, γ = 0.0)
            (material, walls), (_, insulated) =
                works(now, next, moment()), works(merge(now, free), merge(next, free), 0)
            exchange += [material, walls - insulated, insulated, 0]
            changes += 1
        end
        now = next

        result = composite_electrostatic_diagnostics(st, species)
        @test (st.step, st.time) == (steps, steps * h) && result.accounting_defect == 0
        @test near([ps.x[d][1] for ps in species, d = 1:2], stack(X; dims = 1))
        @test near([ps.v[d][1] for ps in species, d = 1:2], stack(V; dims = 1))
        point = (0.1, 0.4)
        @test near(composite_electric_field(st, point), [field(now, moment(), point); 0])
        @test near(result.field_energy, energy(now, moment())) && near(st.mesh_work, mesh)
        ledger = get(result, :electrode, (; last_work = 0, cumulative_work = 0))
        @test near(ledger.last_work, last) && near(ledger.cumulative_work, path)
        found = [result[k] for k in Symbol.(CHANGES, :_transition) if haskey(result, k)]
        @test length(found) == (changes > 0)
        for change in found
            totals = get(change, :cumulative, change)
            @test get(change, :count, 1) == changes
            @test near([get(totals, name, 0) for name in WORKS], exchange)
        end
        push!(states, (; now, record = H._checkpoint_state(st, species)))
        st, species = model(now, program)
        H._restore_checkpoint_state!(st, species, states[end].record)
        restored = contents(H._checkpoint_state(st, species))
        @test isempty(differences(restored, contents(states[end].record)))
    end
    return states
end

@testset "A voltage appears, changes and vanishes between regrids" begin
    changes = (; c = 0.5), :step, (; c = -0.25), :join, :step, (; c = 0.0), :step
    follow((;), :step, :split, :step, changes...)
end

@testset "Voltages change before and after regrids" begin
    changes = (; c = 0.5), :split, :step, (; c = 0.125), :join, :step, (; c = 0.25)
    follow((; c = 0.25), :step, changes..., :step)
end

@testset "A program changes the voltage after given steps" begin
    program = Dict(0 => 0.25, 1 => 0.5, 3 => -0.25)
    follow((; c = 0.25), :step, :step, :split, :step, :step; program)
end

@testset "The material changes at fixed voltages" begin
    changes = (; ε = 3.0), :step, :split, (; ε = 2.5), :step, :join, :step
    follow((; c = 0.25, ε = 2.0), :step, changes...)
end

@testset "Voltage and material change together" begin
    changes = (; c = 0.5, ε = 3.0), :split, :step, (; ε = 2.0), (; c = 0.25), :step
    follow((; c = 0.25, ε = 2.0), :step, changes...)
end

@testset "A dielectric fills the box and leaves it" begin
    changes = (; ε = 2.0), :step, :split, (; ε = 1.0), :step, (; c = 0.0), :step
    follow((; c = 0.25), changes...)
end

@testset "An affine voltage with a dielectric passes through regrids" begin
    follow((; γ = 0.5, ε = 2.0), :step, :split, :step, :join, :step)
end

@testset "The flux through insulated walls changes" begin
    changes = (; d = [0.5, -0.25]), :step, :split, (; d = [-0.5, 0.25]), :step, :join, :step
    follow((; walls = INSULATED, d = [0.25, 0.5]), :step, changes...)
    # The flux may vary along each wall.
    start = (; walls = INSULATED, b = 0.5)
    follow(start, :step, :split, :step, (; b = 0.25), :step)
end

@testset "A material with principal directions turns the field" begin
    changes = (; ε = [3.0 -1; -1 2]), (; d = [0.5, -0.25]), :split, :step
    start = (; walls = INSULATED, d = [0.25, 0.5])
    follow((; start..., ε = [2.0 1; 1 3]), :step, changes...)
    follow((; start..., ε = [2.0 0; 0 0.5]), :step, (; ε = [1.0 0; 0 3]), :step)
end

@testset "Voltage and flux change together between two plates" begin
    changes = (; γ = -0.125, d = [0.0, 0.5]), :step, (; d = [0.0, -0.25]), (; γ = 0.25), :step
    follow((; walls = PLATES, γ = 0.25, d = [0.0, 0.25]), :step, changes...)
end

table("All stories", COST, COUNT, 150)
