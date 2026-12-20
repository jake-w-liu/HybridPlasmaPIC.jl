# Models shared by the controller, boundary and injection tests of the native mixed Hall PIC.

# Ions at the 8 x 8 cell centres with weight dx*dy deposit unit CIC density at
# every node, including the half-volume x faces.
function _mhc_ions(comm)
    origin = MPI.Comm_rank(comm) == 0
    ps = ParticleSet{2,Float64}(origin ? 64 : 0; q = 1, m = 1)
    if origin
        p = 0
        for j = 1:8, i = 1:8
            p += 1
            ps.x[1][p], ps.x[2][p] = (i - 1 / 2) / 8, (j - 1 / 2) / 8
            ps.weight[p] = 1 / 64
            ps.id[p], ps.tag[p] = UInt64(p), UInt32(p)
        end
    end
    return [ps]
end

# Divergence-free tangential profile (Bx = 0, By = By(x)) with transverse Bz.
function _mhc_field(op)
    B = ntuple(_ -> distributed_field(op), 3)
    profiles = (
        nothing,
        I -> 1 / 4 + cospi((I[1] - 1) / 4) / 16,
        I -> 1 / 8 + sinpi((I[1] - 1) / 8) / 16 + cospi((I[2] - 1) / 4) / 32,
    )
    for c = 2:3
        values = PencilArrays.global_view(B[c])
        for I in CartesianIndices(values)
            values[I] = profiles[c](Tuple(I))
        end
    end
    return B
end

_mhc_operators(comm) = distributed_mixed_shock_operators((9, 8), (1.0, 1.0); comm)

_mhc_bits(fields) = map(a -> copy(reinterpret(UInt64, parent(a))), fields)

function _mhb_model(comm, closure; movers = (), options...)
    op = _mhc_operators(comm)
    function uniform(value)
        field = distributed_field(op)
        fill!(parent(field), value)
        return field
    end
    B = ntuple(_ -> uniform(0.0), 3)
    rest = only(_mhc_ions(comm))
    count = nparticles(rest)
    extra = count == 0 ? 0 : length(movers)
    ps = ParticleSet{2,Float64}(count + extra; q = 1, m = 1)
    for (target, source) in zip((ps.x..., ps.weight, ps.id), (rest.x..., rest.weight, rest.id))
        copyto!(target, source)
    end
    for (k, mover) in enumerate(movers[1:extra])
        p = count + k
        ps.x[1][p], ps.x[2][p] = mover.x
        ps.v[1][p], ps.v[2][p], ps.v[3][p] = mover.v
        ps.weight[p], ps.id[p] = 1 / 64, mover.id
    end
    pressure = nothing
    if closure isa EvolvingElectrons
        pressure = uniform(1.0)
        options = merge((electron_inflow_pressure = (1.0, 1.0),), NamedTuple(options))
    end
    physics = HybridModel(closure; nfloor = 1 / 16)
    return distributed_mixed_hall_pic(op, physics, [ps], B; pressure, options...)
end
