# QuantumToolbox.jl adapter (adapters/_contract/PROTOCOL.md), CPU and CUDA.
#
# Julia port of the contract helpers (JSONL serve loop, sha256-obs-v1
# checksum, RFC §4.6 timing boundary) plus per-problem native construction
# for A1/A2/S1. Construction is hard-dispatched per problem id with every
# constant taken from the spec dict; structural correctness is enforced
# externally by the conformance gate (A1/A2 vs certified closed forms) and
# the S1 dual-framework agreement gate — the same cross-checks the generic
# Python evaluator gets.
#
# CUDA path: operators are converted with the QuantumToolboxCUDAExt `cu`
# at word_size 64 (complex128 track); the CUDA stack is loaded only when
# requested, so cpu runs on a GPU box stay honestly on CPU (P2).
#
# Run: julia --project=envs/quantumtoolbox_jl --startup-file=no \
#        adapters/quantumtoolbox_jl/adapter.jl --device cpu|cuda

import JSON
using SHA: sha256
using TOML
using QuantumToolbox
using LinearAlgebra: BLAS

# sha256-obs-v1 writes little-endian byte streams natively.
@assert Base.ENDIAN_BOM == 0x04030201 "adapter requires a little-endian host"

function parse_device(args)
    idx = findfirst(==("--device"), args)
    idx === nothing && return "cpu"
    idx < length(args) || error("--device requires a value")
    device = args[idx + 1]
    device in ("cpu", "cuda") || error("unknown device $device")
    return device
end

const DEVICE = parse_device(ARGS)
if DEVICE == "cuda"
    # Loading CUDACore + cuSPARSE triggers QuantumToolboxCUDAExt (cu for Qobj).
    @eval using CUDA, CUDACore, cuSPARSE
    CUDA.functional() || error("device cuda requested but CUDA is not functional " *
                               "(no silent CPU fallback: that would confound the measurement)")
end

# Device placement for prepared operators; identity on the cpu path.
# cu(...) keeps word_size 64 by default — the complex128 track (RFC §4.5).
to_device(x) = DEVICE == "cuda" ? cu(x) : x

const ROOT = get(ENV, "LINDBENCH_ROOT", normpath(joinpath(@__DIR__, "..", "..")))
const ADAPTER_NAME = "quantumtoolbox_jl-$(DEVICE)"

contract_version() =
    TOML.parsefile(joinpath(ROOT, "problems", "protocol.toml"))["protocol"]["contract_version"]

# ---------------------------------------------------------------------------
# Contract helpers (Julia ports of adapters/_contract/{checksum,timing}.py)
# ---------------------------------------------------------------------------

function observables_checksum(obs::Dict{String,Vector{Float64}})
    io = IOBuffer()
    for name in sort!(collect(keys(obs)))
        arr = obs[name]
        write(io, codeunits(name))
        write(io, UInt8(0))
        write(io, Int64(1))            # ndim
        write(io, Int64(length(arr)))  # shape
        write(io, arr)                 # float64, native little-endian
    end
    return bytes2hex(sha256(take!(io)))
end

"""RFC §4.6 boundary: timer stops only after observables are materialized as
plain Float64 host vectors; the checksum is computed from those exact arrays."""
function timed_solve(f::Function)
    t_start = time_ns()
    raw = f()
    observables = Dict{String,Vector{Float64}}(k => Vector{Float64}(v) for (k, v) in raw)
    t_stop = time_ns()
    return (observables, (t_stop - t_start) / 1e9, observables_checksum(observables))
end

function timed_call(f::Function)
    t_start = time_ns()
    result = f()
    return (result, (time_ns() - t_start) / 1e9)
end

peak_host_mb() = Sys.maxrss() / 1024^2

function env_capture()
    libs = Dict(
        "QuantumToolbox" => string(pkgversion(QuantumToolbox)),
        "julia" => string(VERSION),
        "blas_threads" => string(BLAS.get_num_threads()),
    )
    if DEVICE == "cuda"
        libs["CUDA.jl"] = string(pkgversion(CUDA))
        libs["cuda_runtime"] = string(CUDA.runtime_version())
        libs["cuda_driver"] = string(CUDA.driver_version())
    end
    return Dict(
        "pid" => getpid(),
        "python" => "julia $(VERSION)",
        "platform" => Sys.MACHINE,
        "libs" => libs,
        "cache_buster" => get(ENV, "LINDBENCH_CACHE_BUSTER", ""),
    )
end

# ---------------------------------------------------------------------------
# Spec resolution (params + variant) and native problem construction
# ---------------------------------------------------------------------------

function resolved_params(problem::AbstractDict, variant::String)
    params = Dict{String,Float64}(k => Float64(v) for (k, v) in problem["params"])
    variants = get(problem, "variants", Dict())
    if haskey(variants, variant) && haskey(variants[variant], "params")
        for (k, v) in variants[variant]["params"]
            params[k] = Float64(v)
        end
    end
    return params
end

function checkpoint_grid(problem::AbstractDict)
    cp = problem["checkpoints"]
    t0, t1, n = Float64(cp["t_start"]), Float64(cp["t_end"]), Int(cp["n"])
    return [t0 + (t1 - t0) * k / (n - 1) for k in 0:(n - 1)]
end

function build_problem(problem::AbstractDict, cell::AbstractDict, variant::String)
    id = problem["meta"]["id"]
    p = resolved_params(problem, variant)
    if id == "A1"
        variant == "default" || error("undeclared variant $variant for A1 (N/S)")
        H = p["Delta"] / 2 * sigmaz() + p["Omega"] / 2 * sigmax()
        c_ops = [sqrt(p["gamma1"]) * sigmam(), sqrt(p["gamma_phi"] / 2) * sigmaz()]
        e_names = ["sigma_x", "sigma_y", "sigma_z"]
        e_ops = [sigmax(), sigmay(), sigmaz()]
        psi0 = basis(2, 1)  # |g>: basis order (e, g), CONVENTIONS.md §3
        return (H, c_ops, e_names, e_ops, psi0)
    elseif id == "A2"
        variant == "lindblad" || error("undeclared variant $variant for A2 (N/S)")
        N = Int(cell["N"])
        a = destroy(N)
        H = p["Delta"] * a' * a + p["epsilon"] * (a + a')
        c_ops = [sqrt(p["kappa"]) * a]
        e_names = ["n", "re_a", "im_a"]
        e_ops = [a' * a, (a + a') / 2, (a - a') / 2im]
        psi0 = fock(N, 0)
        return (H, c_ops, e_names, e_ops, psi0)
    elseif id == "S1"
        variant == "rotating" || error("undeclared variant $variant for S1 (N/S)")
        N = Int(cell["N"])
        a = tensor(destroy(N), qeye(2))
        sm = tensor(qeye(N), sigmam())
        sz = tensor(qeye(N), sigmaz())
        delta_c = p["omega_c"] - p["omega_d"]
        delta_q = p["omega_q"] - p["omega_d"]
        H = delta_c * a' * a + delta_q / 2 * sz + p["g"] * (a' * sm + a * sm') +
            p["F"] * (a + a')
        c_ops = [
            sqrt(p["gamma"] * (1 + p["n_th"])) * a,
            sqrt(p["gamma"] * p["n_th"]) * a',
            sqrt(p["gamma"]) * sm,
        ]
        e_names = ["n_cavity", "sigma_z"]
        e_ops = [a' * a, sz]
        psi0 = tensor(fock(N, 0), basis(2, 0))  # |0> ⊗ |e> (e is qubit index 0)
        return (H, c_ops, e_names, e_ops, psi0)
    end
    error("undeclared problem $id (N/S)")
end

# ---------------------------------------------------------------------------
# Protocol server
# ---------------------------------------------------------------------------

const HANDLES = Dict{String,Any}()
const STATE = Dict{String,Any}("call_index" => 0, "seed" => nothing)

capabilities() = Dict(
    "problems" => ["A1", "A2", "S1"],
    "tasks" => ["T1"],
    "variants" => Dict("A1" => ["default"], "A2" => ["lindblad"], "S1" => ["rotating"]),
    "devices" => [DEVICE],
    "dtypes" => ["complex128"],
    "batching" => "none",
    "gradient_modes" => [],
    # Tsit5 (adaptive RK45); DiffEq saveat=tlist -> dense output (RFC §5.1, §4.2).
    "integrator_family" => "adaptive_rk45",
    "checkpoint_mechanism" => "dense_output",
)

function op_prepare(request::AbstractDict)
    get(request, "dtype", "complex128") == "complex128" ||
        error("$ADAPTER_NAME entry runs the complex128 track only")
    get(request, "device", "cpu") == DEVICE ||
        error("$ADAPTER_NAME entry was launched for device $DEVICE")
    problem = request["problem"]
    cell = Dict{String,Any}(get(request, "cell", Dict()))
    variant = something(get(request, "variant", nothing),
                        get(problem["meta"], "default_variant", "default"))
    # Device conversion happens inside the timed build: setup_s = construction
    # + host-to-device transfer, per RFC §4.6.
    built, setup_s = timed_call(() -> begin
        (H, c_ops, e_names, e_ops, psi0) = build_problem(problem, cell, String(variant))
        Dict(
            "H" => to_device(H),
            "c_ops" => [to_device(c) for c in c_ops],
            "e_names" => e_names,
            "e_ops" => [to_device(e) for e in e_ops],
            "psi0" => to_device(psi0),
            "tlist" => checkpoint_grid(problem),
        )
    end)
    handle = "h$(length(HANDLES))"
    HANDLES[handle] = built
    return Dict("handle" => handle, "setup_s" => setup_s, "compile_s" => nothing)
end

function op_solve(request::AbstractDict)
    built = HANDLES[request["handle"]]
    tol = request["tolerance"]
    observables, solve_s, checksum = timed_solve(() -> begin
        sol = mesolve(
            built["H"], built["psi0"], built["tlist"], built["c_ops"];
            e_ops = built["e_ops"],
            progress_bar = Val(false),
            reltol = Float64(tol["rtol"]),
            abstol = Float64(tol["atol"]),
        )
        # Mandatory device sync before materialization (RFC §4.6).
        DEVICE == "cuda" && CUDA.synchronize()
        Dict(name => real.(sol.expect[i, :]) for (i, name) in enumerate(built["e_names"]))
    end)
    STATE["call_index"] += 1
    return Dict(
        "payload" => Dict(
            "solve_s" => solve_s,
            "observables" => observables,
            "checksum" => Dict("algo" => "sha256-obs-v1", "value" => checksum),
            "peak_mem" => Dict("host_mb" => peak_host_mb(), "device_mb" => nothing),
            "env" => env_capture(),
            "call_index" => STATE["call_index"],
            "solver_stats" => Dict(
                "integrator" => "Tsit5(QuantumToolbox default)",
                "integrator_family" => "adaptive_rk45",
                "checkpoint_mechanism" => "dense_output",
                "julia_threads" => Threads.nthreads(),
                "device" => DEVICE,
                # cu() default layout: dense -> CuArray, sparse -> CuSparseMatrixCSC.
                "data_layer" => DEVICE == "cuda" ? "CUDA (word_size=64)" : "SparseMatrixCSC",
            ),
        ),
    )
end

function handle_request(request::AbstractDict)
    op = request["op"]
    op == "capabilities" && return Dict("capabilities" => capabilities())
    op == "prepare" && return op_prepare(request)
    op == "solve" && return op_solve(request)
    if op == "seed"
        STATE["seed"] = request["value"]
        return Dict()
    end
    op == "shutdown" && return Dict()
    error("unknown op $op")
end

function main()
    # Reserve the protocol channel; route stray prints (Julia or BLAS level)
    # to stderr so framing cannot be corrupted (PROTOCOL.md §1).
    dup_fd = Base.Libc.dup(RawFD(1))
    protocol_out = Base.fdio(Int(reinterpret(Int32, dup_fd)), true)
    redirect_stdout(stderr)
    emit(obj) = (write(protocol_out, JSON.json(obj) * "\n"); flush(protocol_out))

    emit(merge(
        Dict(
            "type" => "hello",
            "contract_version" => contract_version(),
            "adapter" => ADAPTER_NAME,
            "library" => "QuantumToolbox.jl",
            "library_version" => string(pkgversion(QuantumToolbox)),
        ),
        env_capture(),
    ))

    for line in eachline(stdin)
        isempty(strip(line)) && continue
        rid = nothing
        local op = ""
        try
            request = JSON.parse(line)
            rid = get(request, "id", nothing)
            op = String(request["op"])
            response = handle_request(request)
            emit(merge(Dict("id" => rid, "ok" => true), response))
        catch exc
            showerror(stderr, exc, catch_backtrace())
            println(stderr)
            emit(Dict(
                "id" => rid,
                "ok" => false,
                "error" => Dict("type" => string(typeof(exc)), "message" => sprint(showerror, exc)),
            ))
        end
        op == "shutdown" && break
    end
end

main()
