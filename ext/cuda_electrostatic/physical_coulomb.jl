# Local Takizuka–Abe rate, in the units of the resident Poisson problem.
# All configuration is host data. Only the bounded significand and exponent
# enter device arithmetic. Occupancies and weights come from the closing cells.
const _CESLocalRate = @NamedTuple{rate_mantissa::Float64, rate_exponent::Int32}
const _CESCartesianRate =
    @NamedTuple{rate_mantissa::Float64, rate_exponent::Int32, dimensions::Int32}
const _CESPhysicalRate = Union{_CESLocalRate,_CESCartesianRate}
@inline _ch_zero(a::_CESPhysicalRate) = _ch_zero(a.rate_mantissa)
@inline _ces_coulomb_rate_parts(a::_CESPhysicalRate) = (a.rate_mantissa, a.rate_exponent)
@inline _ces_rate_dimension(::_CESLocalRate) = Int32(1)
@inline _ces_rate_dimension(a::_CESCartesianRate) = a.dimensions
@inline _ces_rate_like(::_CESLocalRate, parts) = _CESLocalRate(parts)
@inline _ces_rate_like(a::_CESCartesianRate, parts) = _CESCartesianRate((parts..., a.dimensions))
_ces_rate_tag(dx, f, e) = _CESLocalRate((f, Int32(e)))
_ces_rate_tag(dx::Tuple, f, e) = _CESCartesianRate((f, Int32(e), Int32(length(dx))))

function _ces_local_rate(left, right, dx, dt, log_value, epsilon, number_scale)
    if iszero(log_value) || iszero(left.q) || iszero(right.q)
        return _ces_rate_tag(dx, 0.0, 0)
    end
    f, e = _CH._coulomb_scaled_channel(
        dt,
        number_scale,
        log_value,
        left.q,
        right.q,
        left.m,
        right.m,
        epsilon,
        dx isa Tuple ? dx : (dx,),
    )
    return _ces_rate_tag(dx, f, e)
end

function _ces_physical_coulomb(settings, dt, species, dx, seed, u_floor, weight_policy)
    for name in (:epsilon0, :weight_to_number)
        haskey(settings, name) && getproperty(settings, name) isa Real || throw(
            ArgumentError(
                "CUDA physical Coulomb scattering requires epsilon0 and weight_to_number",
            ),
        )
    end
    epsilon0 = _ch_positive("physical Coulomb epsilon0", _ces_signed(settings.epsilon0, "epsilon0"))
    weight_to_number = _ch_positive(
        "physical weight_to_number",
        _ces_signed(settings.weight_to_number, "weight_to_number"),
    )
    log = settings.coulomb_log
    n = length(species)
    log isa Union{Real,Matrix{<:Real}} ||
        throw(ArgumentError("CUDA coulomb_log must be a real scalar or a host matrix"))
    _CH._validate_coulomb_logs(log, n, Float64)
    coefficient(i, j) = _ces_signed(log isa Real ? log : log[i, j], "Coulomb logarithm")
    diagonal = ntuple(i -> coefficient(i, i), n)
    gcdt = ntuple(n) do i
        _ces_local_rate(species[i], species[i], dx, dt, diagonal[i], epsilon0, weight_to_number)
    end
    config = (;
        policy = :physical_cell_takizuka_abe_seeded_triplets_v1,
        cell_policy = :represented_closing_coordinate_dx_v1,
        arithmetic_policy = :physical_scaled_variance_guarded_rne_v1,
        weight_policy,
        epsilon0,
        weight_to_number,
        diagonal,
        gcdt,
        u_floor,
        seed,
    )
    cross = nothing
    for i = 1:n, j = (i+1):n
        a, b = species[i], species[j]
        (iszero(a.q) || iszero(b.q)) && continue
        value = coefficient(i, j)
        iszero(value) && continue
        cross === nothing ||
            throw(ArgumentError("CUDA physical Coulomb supports at most one active cross channel"))
        cross = (;
            policy = :physical_cyclic_shuffled_occupancy_reuse_v1,
            species = (i, j),
            coulomb_log = value,
            gcdt = _ces_local_rate(a, b, dx, dt, value, epsilon0, weight_to_number),
            fractions = _ces_coulomb_mass_fractions(a, b),
            pairing = :reuse,
        )
    end
    return cross === nothing ? config : merge(config, (; cross))
end

# Preserve the physical-rate tag until the angle test. The previously
# prescribed self and cross rates retain their original arithmetic.
@inline _ces_cross_reuse_base(a::_CESPhysicalRate, larger, repeats) =
    _ces_rate_like(a, _ces_cross_reuse_base(_ces_coulomb_rate_parts(a), larger, repeats))
@inline _ces_cross_reuse_amount(a::_CESPhysicalRate, weight) =
    _ces_rate_like(a, _ces_cross_reuse_amount(_ces_coulomb_rate_parts(a), weight))

@inline _ces_self_amount(a::Float64, total, wi, wj) = a
@inline function _ces_self_amount(a::_CESPhysicalRate, total, wi, wj)
    base = _ces_cross_reuse_base(a, total - 1, 1)
    return _ces_cross_reuse_amount(base, max(wi, wj))
end
