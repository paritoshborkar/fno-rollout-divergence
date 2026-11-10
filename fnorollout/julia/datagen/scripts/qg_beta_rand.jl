# Same SingleLayerQG beta-plane forced-turbulence setup as qg_beta_forced.jl, except
# the initial condition is a Gaussian random field with energy spread across multiple
# wavenumbers (fluid already in motion) instead of a fluid at rest.
# Base simulation from GeophysicalFlows SingleLayer QG Beta-plane forced turbulence
# example: https://fourierflows.github.io/GeophysicalFlowsDocumentation/stable/literated/singlelayerqg_betaforced/

using GeophysicalFlows, CUDA, Random, Printf, JLD2, Statistics, NCDatasets, FFTW, TOML

using Statistics: mean
using LinearAlgebra: ldiv!

parsevalsum = FourierFlows.parsevalsum

# --- Simulation Parameters ---
# Any ARGS entry containing '=' is a dotted-key override (e.g. `numerics.nsteps=100`),
# applied on top of the config file. A lone entry without '=' overrides the config path.
function parse_override_value(raw::AbstractString)
    lowered = lowercase(raw)
    lowered == "true" && return true
    lowered == "false" && return false
    int_val = tryparse(Int, raw)
    int_val !== nothing && return int_val
    float_val = tryparse(Float64, raw)
    float_val !== nothing && return float_val
    return raw
end

function apply_override!(config::Dict, override::AbstractString)
    key, raw_value = split(override, '='; limit=2)
    path = split(key, '.')
    node = config
    for k in path[1:end-1]
        node = get!(node, k, Dict{String,Any}())
    end
    node[path[end]] = parse_override_value(raw_value)
    return config
end

# Gaussian random field: covariance ∝ (−Δ + τ²I)^(−α), on the periodic grid. Same
# construction as ns2d_torus_vorticity.jl's initial condition - gives a field with
# energy spread continuously across many wavenumbers (length scale set by τ, spectral
# slope/how fast energy falls off with wavenumber set by α) rather than a single mode.
function sample_gaussian_random_field(resolution; τ, α, rng=Random.default_rng())
    k = fftfreq(resolution, resolution)                      # integer modes 0,1,…,N/2-1,-N/2,…,-1
    kx = reshape(k, resolution, 1)
    ky = reshape(k, 1, resolution)
    k2 = @. (2π * kx)^2 + (2π * ky)^2 # eigenvalues of −Δ

    σ = τ^(α - 1)
    sqrt_eig = @. resolution^2 * sqrt(2.0) * σ * (k2 + τ^2)^(-α / 2)
    sqrt_eig[1, 1] = 0.0 # zero-mean field

    ŵ = sqrt_eig .* randn(rng, ComplexF64, resolution, resolution)
    return real(ifft(ŵ))
end

# Runs one simulation from a fully-resolved config and writes the trajectory to
# output_path. Defined as a function (rather than top-level script code) so a sweep
# driver can `include` this file and call it repeatedly in a single Julia process,
# paying Julia/CUDA's JIT compilation cost once instead of once per sample.
function run_simulation(config::Dict, output_path::String)
    device = CUDA.functional() ? GPU() : CPU()
    println("Using $device to generate vorticity on the grid")

    seed = Int(config["seed"])

    # Numerical and Timestepping parameters
    n = Int(config["numerics"]["n"])                        # 2D resolution = n^2
    stepper = String(config["numerics"]["stepper"])         # timestepper
    dt = Float64(config["numerics"]["dt"])                  # timestep
    nsteps = Int(config["numerics"]["nsteps"])               # total number of time-steps
    save_substeps = Int(config["numerics"]["save_substeps"]) # number of timesteps after which output is saved

    # Physical parameters
    L = Float64(config["physics"]["Lx_over_pi"]) * π  # domain size
    β = Float64(config["physics"]["beta"])             # planetary Potential Vorticity gradient
    μ = Float64(config["physics"]["mu"])               # bottom drag

    # Forcing
    forcing_wavenumber = Float64(config["forcing"]["wavenumber_coefficient"]) * 2π/L  # the forcing wavenumber, `k_f`, for a spectrum that is a ring in wavenumber space
    forcing_bandwidth = Float64(config["forcing"]["bandwidth_coefficient"]) * 2π/L    # the width of the forcing spectrum, `δ_f`
    ε = Float64(config["forcing"]["epsilon"])                                          # energy input rate by the forcing

    # Initial condition (Gaussian random field - see sample_gaussian_random_field above)
    ic_τ = Float64(config["initial_condition"]["grf_tau"])    # length scale
    ic_α = Float64(config["initial_condition"]["grf_alpha"])  # spectral slope

    plotpath = "./plots_randbetaturbulence"
    plotname = "snapshots"
    # Intermediate JLD2 output derived from output_path (unique per sample), not
    # config's jld2_filename, so multiple samples run in one process never collide.
    filepath = splitext(output_path)[1] * ".jld2"
    mkpath(dirname(output_path)) # output_path's directory may not exist yet; filepath needs it too

    grid = TwoDGrid(device; nx=n, Lx=L)
    K = @. sqrt(grid.Krsq)            # a 2D array with the total wavenumber

    forcing_spectrum = @. exp(-(K - forcing_wavenumber)^2 / (2 * forcing_bandwidth^2))
    CUDA.@allowscalar forcing_spectrum[grid.Krsq .== 0] .= 0 # ensure forcing has zero domain-average

    ε0 = parsevalsum(forcing_spectrum .* grid.invKrsq / 2, grid) / (grid.Lx * grid.Ly)
    @. forcing_spectrum *= ε/ε0       # normalize forcing to inject energy at rate ε

    # Set seed for reproducibility
    if device == CPU()
        Random.seed!(seed)
    else
        CUDA.seed!(seed)
    end

    # Calculates forcing at every timestep
    function calcF!(Fh, sol, t, clock, vars, params, grid)
        randn!(Fh)
        @. Fh *= sqrt(forcing_spectrum) / sqrt(clock.dt)
        return nothing
    end

    # --- Problem Setup ---
    prob = SingleLayerQG.Problem(device; nx=n, Lx=L, β, μ, dt, stepper,
        calcF=calcF!, stochastic=true)

    sol, clock, vars, params, grid = prob.sol, prob.clock, prob.vars, prob.params, prob.grid
    x,  y  = grid.x,  grid.y
    Lx, Ly = grid.Lx, grid.Ly

    # --- Initial Condition: random field, energy spread across multiple wavenumbers ---
    q0 = sample_gaussian_random_field(n; τ=ic_τ, α=ic_α)
    SingleLayerQG.set_q!(prob, device_array(device)(q0))

    energy = Diagnostic(SingleLayerQG.energy, prob; nsteps, freq=save_substeps)
    enstrophy = Diagnostic(SingleLayerQG.enstrophy, prob; nsteps, freq=save_substeps)
    diags = [energy, enstrophy] # A list of Diagnostics types passed to "stepforward!" will be updated every timestep.

    if isfile(filepath); rm(filepath); end
    if !isdir(plotpath); mkdir(plotpath); end

    # --- Create solver output ---
    get_sol(prob) = Array(prob.sol) # extracts the Fourier-transformed solution

    function get_u(prob)
        vars, grid, sol = prob.vars, prob.grid, prob.sol

        @. vars.qh = sol

        SingleLayerQG.streamfunctionfrompv!(vars.ψh, vars.qh, params, grid)

        ldiv!(vars.u, grid.rfftplan, -im * grid.l .* vars.ψh)

        return Array(vars.u)
    end

    output = Output(prob, filepath, (:qh, get_sol), (:u, get_u))
    saveproblem(output)
    saveoutput(output)

    # --- Timestepping the problem ---
    startwalltime = time()

    while clock.step < nsteps
        if clock.step % 50save_substeps == 0
            cfl = clock.dt * maximum([maximum(vars.u) / grid.dx, maximum(vars.v) / grid.dy])

            log = @sprintf("step: %04d, t: %d, cfl: %.2f, E: %.4f, Q: %.4f, walltime: %.2f min",
            clock.step, clock.t, cfl, energy.data[energy.i], enstrophy.data[enstrophy.i], (time()-startwalltime)/60)

            println(log)
            flush(stdout)
        end

        stepforward!(prob, diags, save_substeps)
        SingleLayerQG.updatevars!(prob)

        if clock.step % save_substeps == 0
            saveoutput(output)
        end
    end

    savediagnostic(energy, "energy", output.path)
    savediagnostic(enstrophy, "enstrophy", output.path)

    # --- Save to NetCDF5 file ---
    f = jldopen(filepath, "r")
    nx = f["grid/nx"];  ny = f["grid/ny"]
    Lx = f["grid/Lx"];  Ly = f["grid/Ly"]
    xg = collect(Float64, f["grid/x"])
    yg = collect(Float64, f["grid/y"])

    iters = sort(parse.(Int, keys(f["snapshots/t"])))   # keys arrive unsorted
    t  = Float64[f["snapshots/t/$i"] for i in iters]
    nt = length(iters)

    ζ = Array{Float32}(undef, nx, ny, nt)
    for (s, i) in enumerate(iters)
        qh = f["snapshots/qh/$i"]              # == ζh for barotropic
        ζ[:, :, s] .= Float32.(irfft(qh, nx))
    end
    close(f)

    ds = NCDataset(output_path, "c")

    # Julia (column-major) dim order: x fastest. xarray/netCDF4 will see (t, y, x).
    defDim(ds, "x", nx)
    defDim(ds, "y", ny)
    defDim(ds, "t", nt)          # use Inf here if you want an unlimited/appendable time axis

    # coordinate variables sharing dim names → xarray auto-recognizes them as coords
    cx = defVar(ds, "x", Float64, ("x",)); cx[:] = xg
    cy = defVar(ds, "y", Float64, ("y",)); cy[:] = yg
    ct = defVar(ds, "t", Float64, ("t",)); ct[:] = t
    ct.attrib["long_name"] = "model time"

    v = defVar(ds, "zeta", Float32, ("x", "y", "t");
               deflatelevel = 4,
               chunksizes   = (nx, ny, 1))     # one snapshot per chunk; given in Julia dim order
    v[:, :, :] = ζ
    v.attrib["long_name"] = "relative vorticity"

    ds.attrib["beta"]    = β
    ds.attrib["mu"]      = μ
    ds.attrib["epsilon"] = ε
    ds.attrib["k_f"]     = forcing_wavenumber
    ds.attrib["dt"]      = dt
    ds.attrib["ic_grf_tau"]   = ic_τ
    ds.attrib["ic_grf_alpha"] = ic_α
    ds.attrib["Lx"] = Lx;  ds.attrib["Ly"] = Ly
    ds.attrib["axis_order"] = "zeta read as (t, y, x) by xarray/netCDF4"
    # also stamp git SHA + config hash + dataset hash here for the reproducibility triple

    close(ds)

    rm(filepath; force=true) # clean up the per-sample intermediate JLD2 file

    return output_path
end

function main()
    config_path = joinpath(@__DIR__, "..", "configs", "qg_beta_rand.toml")
    overrides = String[]
    for arg in ARGS
        if occursin('=', arg)
            push!(overrides, arg)
        else
            config_path = arg
        end
    end

    config = TOML.parsefile(config_path)
    println("Loaded simulation config from $config_path")
    for override in overrides
        apply_override!(config, override)
        println("Applied override: $override")
    end

    output_path = joinpath(".", String(config["output"]["nc_filename"]))
    run_simulation(config, output_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
