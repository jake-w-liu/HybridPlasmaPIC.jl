const _CollisionalESQ = Rational{BigInt}
const _CollisionalESBudget =
    @NamedTuple{energy::_CollisionalESQ, momentum::NTuple{3,_CollisionalESQ}}
const _CollisionalESWork = @NamedTuple{
    opening_collision::_CollisionalESBudget,
    verlet::_CollisionalESBudget,
    closing_collision::_CollisionalESBudget,
}
const _CollisionalESRun{T} = @NamedTuple{dt::T, count::Int}
const _CollisionalESOpening{D,T,R} = @NamedTuple{
    species::Vector{_ElectrostaticHostParticle{D,T}},
    electric::NTuple{3,Array{T,D}},
    rng::R,
}
const _CollisionalESAccepted{D,T,R} =
    @NamedTuple{opening::_CollisionalESOpening{D,T,R}, work::_CollisionalESWork}

mutable struct _CollisionalESAccounting{D,T,R}
    runs::Vector{_CollisionalESRun{T}}
    initial::Union{Nothing,_CollisionalESBudget}
    cumulative::_CollisionalESWork
    last::Union{Nothing,_CollisionalESAccepted{D,T,R}}
    last_legacy_weights::Bool
end

_ces_budget_op(op, a, b) =
    (energy = op(a.energy, b.energy), momentum = map(op, a.momentum, b.momentum))
_ces_work_add(a::_CollisionalESWork, b::_CollisionalESWork) =
    _CollisionalESWork(map((x, y) -> _ces_budget_op(+, x, y), Tuple(a), Tuple(b)))

# ES and EM measure collision work from stored masses, weights and velocities.
# ES also uses stored E and dx for its field energy. Products, division by two,
# differences and sums across ranks all preserve power-of-two denominators.
_dyadic_collision_budget(value::_CollisionalESBudget) =
    all(x -> ispow2(denominator(x)), (value.energy, value.momentum...))
_ces_valid_work(value::_CollisionalESWork) = all(_dyadic_collision_budget, value)

function _ces_zero_work()
    z = zero(_CollisionalESQ)
    budget = (energy = z, momentum = (z, z, z))
    return _CollisionalESWork((budget, budget, budget))
end

_ces_total_work(work::_CollisionalESWork) = _ces_budget_op(
    +,
    _ces_budget_op(+, work.opening_collision, work.verlet),
    work.closing_collision,
)

function _ces_accounting(::FourierGrid{D,T}, rng::R) where {D,T,R}
    return _CollisionalESAccounting{D,T,R}(
        _CollisionalESRun{T}[],
        nothing,
        _ces_zero_work(),
        nothing,
        false,
    )
end

function _ces_budget(species, field)
    return (
        energy = _kinetic_energy_rational(species) + field,
        momentum = _momentum_rational(species),
    )
end

_ces_field_energy(grid, electric) =
    prod(_exact_rational, grid.dx) * _field_square_sum_exact(electric) / 2

function _ces_accounting_init!(ledger, initial)
    empty!(ledger.runs)
    ledger.initial = initial
    ledger.cumulative = _ces_zero_work()
    ledger.last = nothing
    ledger.last_legacy_weights = false
    return nothing
end

function _ces_capture_opening(st)
    return (
        species = deepcopy(st.species),
        electric = map(copy, st.inner.E),
        rng = deepcopy(st.rng),
    )
end

function _ces_accounting_candidate(ledger, input, staged, dt)
    expected =
        _ces_budget_op(+, ledger.initial::_CollisionalESBudget, _ces_total_work(ledger.cumulative))
    isequal(expected, staged.before) ||
        throw(ArgumentError("collisional ES opening differs from its accounted energy or momentum"))
    cumulative = _ces_work_add(ledger.cumulative, staged.work)
    runs = ledger.runs
    extend = !isempty(runs) && isequal(last(runs).dt, dt)
    count = extend ? Base.checked_add(last(runs).count, 1) : 1
    extend || sizehint!(runs, Base.checked_add(length(runs), 1); shrink = false)
    return (;
        last = (opening = input, work = staged.work),
        cumulative,
        run = (dt = dt, count = count),
        extend,
    )
end

function _ces_publish_accounting!(ledger, candidate)
    if candidate.extend
        ledger.runs[end] = candidate.run
    else
        push!(ledger.runs, candidate.run)
    end
    ledger.last = candidate.last
    ledger.last_legacy_weights = false
    ledger.cumulative = candidate.cumulative
    return nothing
end
