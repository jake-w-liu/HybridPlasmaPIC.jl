include(joinpath(pwd(), "benchmark/pencil_implicit_wave.jl"))
import SHA, Serialization, LinearAlgebra
const HP = HybridPlasmaPIC
const XP = Base.get_extension(HP, :HybridPlasmaPICPencilFFTSExt)
function digest(st)
    io = IOBuffer()
    for x in XP._implicit_pencil_arrays(st.fields)
        write(io, parent(x))
    end
    for p in st.owners
        for x in (p.x..., p.v..., p.id, p.weight, p.tag)
            write(io, x)
        end
    end
    print(io, repr(st.last_report), " ", repr(implicit_em_diagnostics(st)))
    return bytes2hex(SHA.sha256(take!(io)))
end
function inspect(f, name)
    f()
    bytes = typemax(Int)
    for _ = 1:4
        count = @allocated f()
        bytes = min(count, bytes)
    end
    low, high = MPI.Allreduce(bytes, min, COMM), largest(bytes)
    RANK == 0 && println("alloc ", name, " ", low, " ", high)
end
function audit()
    st = make()
    for j = 1:8
        step!(st, st.owners, 1 / 8)
        d = digest(st)
        data = MPI.Gather(Vector{UInt8}(codeunits(d)), COMM; root = 0)
        if RANK == 0
            for r = 0:RANKS-1
                println("bits rank=$r step=$j ", String(data[64r+1:64r+64]))
            end
            flush(stdout)
        end
    end
    w = st.work
    g = st.g
    f = XP._implicit_pencils(g, w.endpoint)
    mid = XP._implicit_pencils(g, w.midpoint)
    q = XP._PENCIL_IMPLICIT_CONTEXT
    p = w.midpoint_species[w.mobile]
    m = HP._implicit_pic_right_preconditioner(st)
    dest = similar(w.z)
    inspect("diagnostics") do
        implicit_em_diagnostics(st)
    end
    inspect("constraints") do
        HP._implicit_em_constraint_defects(w, w.endpoint, w.old.rho_n, w.h, true)
    end
    inspect("fft") do
        HP.distributed_fft_forward!(g.spectral, g.fft, g.physical)
        HP.distributed_fft_inverse!(g.physical, g.fft, g.spectral)
    end
    inspect("vacuum") do
        LinearAlgebra.mul!(dest, m, w.z)
    end
    inspect("projection") do
        XP._implicit_pencil_projection(st, (w.endpoint.Jraw..., w.endpoint.E..., w.endpoint.B...))
    end
    inspect("charge") do
        XP._pencil_deposit_charge!(f.rho_np1, st, w.endpoint_species, q)
    end
    inspect("current") do
        XP._pencil_deposit_moments!(
            f.Jraw,
            p,
            g,
            st._layout,
            (0.0, 0.0, 0.0),
            (1, 2, 3),
            st.shape,
            q,
        )
    end
    inspect("gather") do
        XP._pencil_gather_fields(
            (mid.E, mid.B),
            p,
            g,
            st._layout,
            q,
            st.shape,
            Val(false);
            destination = (w.Ep, w.Bp),
        )
    end
    inspect("defects") do
        HP._implicit_em_defects!(Returns(nothing), dest, st, w.z, false)
    end
    inspect("residual") do
        HP._implicit_em_residual!(dest, st, w.z, false)
    end
    inspect("migration") do
        XP._pencil_migrate(w.endpoint_species, g, st._layout, q)
    end
    MPI.Barrier(COMM)
end
audit()
