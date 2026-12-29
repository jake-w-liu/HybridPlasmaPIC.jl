# Couple the actual local CUDA kernels on one physical, periodic grid.
# Only endpoint scalars close the halos. No MPI communicator is used here.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() || error("Physical NVIDIA device required")
CUDA.allowscalar(false)
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
include("../../benchmark/cuda_mpi_electrostatic/reference.jl")
include("../../benchmark/cuda_mpi_electrostatic/checks.jl")

function periodic_field!(st, rows, shape, geom, fields, halo, scratch)
    L, dx, n = geom[1:3]
    T = typeof(dx)
    launch(f, args...) = K._ch_launch!(st, "periodic charge and Gauss", f, n, args...)
    fill!(halo, zero(T))
    for ps in rows
        K._ch_launch!(
            st,
            "periodic scatter",
            K._dcp_charge!,
            length(ps.id),
            halo,
            only(ps.x),
            ps.weight,
            ps.q,
            geom...,
        )
    end
    if shape isa CIC
        launch(
            K._dcp_close_charge!,
            fields.rho,
            halo,
            K._dcp_scalar(halo, n + 1, st),
            T(BACKGROUND),
        )
    else
        right = Tuple(K._dcp_host_values(halo, n + 2, 2, st))
        launch(
            K._dcp_close_tsc_charge!,
            fields.rho,
            halo,
            right,
            K._dcp_scalar(halo, 1, st),
            T(BACKGROUND),
        )
    end
    launch(K._dcp_scaled_sum_input!, scratch, fields.rho, n)
    mean = sum(scratch)
    @test mean isa T
    launch(K._dcp_gauss_increment!, scratch, fields.rho, mean, dx)
    accumulate!(+, fields.Ex, scratch)
    tail = K._dcp_scalar(fields.Ex, n, st)
    launch(K._dcp_close_prefix!, fields.Ex, 1, n, zero(T), tail)
    launch(K._dcp_scaled_sum_input!, scratch, fields.Ex, n)
    launch(K._dcp_field_mean!, fields.Ex, sum(scratch))
    return (K._dcp_scalar(fields.Ex, n, st), K._dcp_scalar(fields.Ex, 1, st))
end

function local_verlet(case)
    T, shape = case.T, case.shape
    arbitrary = case.migration == :arbitrary
    geom = (T(LENGTH), T(DX), CELLS, 1, CELLS, shape)
    st = (; status = K._CHStatus(undef, 3), stream = CUDA.stream())
    rows = K._cye_restore_particles(T, populations(T, initial_rows(case), 0, 1))
    @test all(ps -> eltype(only(ps.x)) === T, rows)
    fields = K._dcp_fields(T, CELLS)
    scratch = similar(fields.rho)
    halo = similar(scratch, CELLS + K._dcp_charge_halo_width(shape))
    motion = [K._dcp_motion(length(ps.id), arbitrary, T) for ps in rows]
    solve!() = periodic_field!(st, rows, shape, geom, fields, halo, scratch)
    faces = solve!()
    layout = K._ch_device_vector([CELLS])
    dt = T(DT)
    kicks = [K._cex_kick(ps, dt) for ps in rows]
    for step = 0:2
        expected = reference(case, step)
        if step > 0
            for (ps, w, kick) in zip(rows, motion, kicks)
                args = (only(ps.x), ps.v[1])
                if arbitrary
                    K._ch_launch!(
                        st,
                        "periodic direct drift",
                        K._dcp_general_drift!,
                        length(ps.id),
                        w.x,
                        w.vx,
                        w.masks,
                        w.arbitrary.destination,
                        w.arbitrary.winding,
                        args...,
                        ps.weight,
                        fields.Ex,
                        ps.q,
                        kick,
                        dt,
                        geom[1:3]...,
                        layout,
                        0,
                        geom[4:6]...,
                        faces,
                    )
                else
                    K._ch_launch!(
                        st,
                        "periodic drift",
                        K._dcp_drift!,
                        length(ps.id),
                        w.x,
                        w.vx,
                        w.masks,
                        args...,
                        fields.Ex,
                        kick,
                        dt,
                        geom...,
                        faces,
                    )
                end
                copyto!(only(ps.x), w.x)
                copyto!(ps.v[1], w.vx)
            end
            if arbitrary
                winding = ntuple(i -> sum(w -> sum(w.arbitrary.winding[i]), motion), 2)
                @test check_values(T, winding, expected.winding) <= error_limit(T)
            end
            faces = solve!()
            for (ps, kick) in zip(rows, kicks)
                K._ch_launch!(
                    st,
                    "periodic closing kick",
                    K._dcp_finish!,
                    length(ps.id),
                    ps.v[1],
                    only(ps.x),
                    fields.Ex,
                    kick,
                    geom...,
                    faces,
                )
            end
        end
        markers = Marker[]
        for (s, ps) in enumerate(map(K._ch_host_particle, rows))
            for p in eachindex(ps.id)
                push!(
                    markers,
                    Marker(s, ps.id[p], ps.tag[p], ps.x[1][p], map(v -> v[p], ps.v), ps.weight[p]),
                )
            end
        end
        rho, Ex = Array(fields.rho), Array(fields.Ex)
        mesh = (; rho, Ex)
        actual = (rows = sort!(markers; by = p -> p.id), mesh = mesh)
        err = check_physics(T, actual, expected)
        @test err <= error_limit(T)
        residual = (Float64.(Ex) .- circshift(Float64.(Ex), 1)) ./ DX .- Float64.(rho)
        gauss = maximum(abs, residual .+ sum(Float64, rho) / CELLS)
        @test gauss <= gauss_limit(T)
        println((; schema = case.schema, step, max_scaled_error = err, gauss))
    end
end

@testset "Periodic slab compared with direct convolution, schema $schema" for schema in (
    5,
    6,
    7,
    8,
    21,
    22,
    23,
    24,
)
    local_verlet(experiment(schema))
end
