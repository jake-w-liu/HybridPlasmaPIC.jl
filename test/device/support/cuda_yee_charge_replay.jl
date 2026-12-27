@testset "Yee charge on save and restore $relativistic $certificate $subcycles" for (
        relativistic,
        certificate,
    ) in (
        (false, :batch),
        (true, :batch),
        (false, :particle),
    ),
    subcycles in (1, 2)

    function build_charge()
        x = [0.0, 2.0, 4.0, 6.0]
        ps = population(x, ntuple(_ -> zeros(4), 3); q = 1, weight = fill(2.0, 4))
        return init!(
            cuda_yee_em_stepper(
                (4,),
                (8.0,),
                ps;
                dt = 1.0,
                background_charge = -1.0,
                relativistic,
                boris_certificate = certificate,
                subcycles,
            ),
        )
    end
    model, dest = build_charge(), build_charge()
    step!(model)
    step!(model)
    saved, before = snapshot(model), snapshot(dest)
    @test all(iszero, saved.fields.rho)
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
        save_checkpoint(raw, model)
        archive_run(arc, model; rng_seed = 34)
        original = read(raw), read(arc)
        meta = load_run(arc).meta
        # The total charge and all fields, orbits and impulses still agree.
        # The nodal charge changes at the first two sites.
        shifted = [3.0, 1.0, 2.0, 2.0]
        copyto!(only(model.species).weight, shifted)
        @test_throws "charge replay" save_checkpoint(raw, model)
        @test_throws "charge replay" archive_run(arc, model; rng_seed = 34)
        @test (read(raw), read(arc)) == original
        copyto!(only(model.species).weight, only(saved.species).weight)
        @test isequal(snapshot(model), saved)

        for damage in (:weight, :closing, :opening, :fine)
            if damage in (:opening, :fine)
                hasproperty(saved, :previous_position) || continue
                damage === :fine && subcycles == 1 && continue
            end
            bad = deepcopy(saved)
            if damage === :weight
                copyto!(only(bad.species).weight, shifted)
            elseif damage === :closing
                bad.fields.rho[1] = 1.0
            elseif damage === :fine
                bad.subcycle_history.fields[1].rho[1] = 1.0
            else
                bad.previous.rho[1] = 1.0
            end
            serialize(raw, bad)
            save_run(arc, bad, meta)
            for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
                @test_throws "charge replay" restore!(dest, path)
                @test isequal(snapshot(dest), before)
            end
        end
        @test isequal(snapshot(step!(dest)), snapshot(step!(build_charge())))
    end
end

@testset "Yee charge on a short ring with $shape" for shape in (CIC(), TSC(), PCS())
    # Repeated stencil nodes, ties on both sides of the TSC center, wrapping
    # and a zero-weight marker whose cubic would underflow.
    x = [0x1p-600, 0.5, prevfloat(0.5), nextfloat(0.5), 1.5, prevfloat(2.0)]
    weight = [0.0, 1.0, 0.1, 1 / 3, 0.125, 0.25]
    ps = population(x, ntuple(_ -> zeros(length(x)), 3); q = -2, weight)
    st = init!(cuda_yee_em_stepper((2,), (2.0,), ps; dt = 0.25, shape))
    saved = snapshot(st)
    mktempdir() do dir
        path = joinpath(dir, "state")
        save_checkpoint(path, st)
        @test isequal(snapshot(load_checkpoint!(st, path)), saved)
        if shape isa PCS
            # The same chart with nonzero density must reject lost products.
            bad = deepcopy(saved)
            bad.species[1].weight[1] = 1.0
            serialize(path, bad)
            @test_throws "unresolved deposit" load_checkpoint!(st, path)
            @test isequal(snapshot(st), saved)
        end
    end
end

@testset "Yee charge cancellation in either atomic order" begin
    # In each cell the first species supplies -2^54. Adding 1 then 2^54
    # gives zero, while adding 2^54 then 1 gives one.
    x = [0.0, 1.0, 2.0, 3.0]
    function at_rest(y, q, weight)
        return population(y, ntuple(_ -> zeros(length(y)), 3); q, weight)
    end
    negative = at_rest(x, -1, fill(0x1p54, 4))
    positive = at_rest(repeat(x; inner = 2), 1, repeat([1.0, 0x1p54], 4))
    model = init!(cuda_yee_em_stepper((4,), (4.0,), [negative, positive]; dt = 0.25))
    saved = snapshot(model)
    @test all(v -> v in (0.0, 1.0), saved.fields.rho)
    mktempdir() do dir
        path = joinpath(dir, "state")
        save_checkpoint(path, model)
        @test isequal(snapshot(load_checkpoint!(model, path)), saved)
        for v in (0.0, 1.0, 64.0)
            # Use the exact Gauss seed for each constant mode. The last
            # value is outside the accumulation bound even under cancellation.
            ref = at_rest(x, 1, fill(v, 4))
            seed = snapshot(init!(cuda_yee_em_stepper((4,), (4.0,), ref; dt = 0.25)))
            candidate = (; saved..., fields = seed.fields, previous = seed.previous)
            serialize(path, candidate)
            if v == 64.0
                @test_throws "charge replay" load_checkpoint!(model, path)
                @test snapshot(model).fields.rho == ones(4)
            else
                @test isequal(snapshot(load_checkpoint!(model, path)), candidate)
                save_checkpoint(path, model)
            end
        end
    end
end

@testset "Yee signed cancellation at the finite range limits" for a in (floatmin(), 0x1p1023)
    x = [0.0, 1.0, 2.0, 3.0]
    # Background -a, two positive increments a, then one negative increment
    # -a. At the upper limit the positive subtotal itself exceeds Float64.
    pos = population(repeat(x, 2), ntuple(_ -> zeros(8), 3); q = 1, weight = fill(a, 8))
    neg = population(x, ntuple(_ -> zeros(4), 3); q = -1, weight = fill(a, 4))
    st = init!(cuda_yee_em_stepper((4,), (4.0,), [pos, neg]; dt = 0.25, background_charge = -a))
    saved = snapshot(st)
    @test all(iszero, saved.fields.rho)
    mktempdir() do dir
        path = joinpath(dir, "state")
        save_checkpoint(path, st)
        @test isequal(snapshot(load_checkpoint!(st, path)), saved)
        bad = deepcopy(saved)
        bad.fields.rho[1] = bad.previous.rho[1] = a
        serialize(path, bad)
        @test_throws "charge replay" load_checkpoint!(st, path)
        @test isequal(snapshot(st), saved)
    end
end
