#########################
# Proyecto: M/M/1 + OLS + rezagos + correlación móvil optimizada
# Autor: Alejandro Téllez
# Fecha: 2025-10-18
#########################

using Random
import Base.Threads

# ---------- 1) OLS con Cholesky ----------
function ols(X::AbstractMatrix, y::AbstractVector)
    n, p = size(X)
    @assert length(y) == n "X e y deben tener el mismo número de filas"
    μy = mean(y)
    XtX = X'X
    Xty = X'y
    F = cholesky(Symmetric(XtX))
    β = F \ Xty
    ŷ = X*β
    r  = y .- ŷ
    sst = sum((y .- μy).^2)
    sse = sum(r.^2)
    r2  = 1 - sse/sst
    return (β=β, yhat=ŷ, resid=r, r2=r2)
end

# ---------- 2) Matriz de rezagos ----------
function lagmatrix(x::AbstractVector{<:Real}, kmax::Int)
    n = length(x)
    M = Matrix{Float64}(undef, n, kmax)
    @inbounds for k in 1:kmax
        for i in 1:n
            j = i - k
            M[i,k] = j >= 1 ? float(x[j]) : NaN
        end
    end
    return M
end

# ---------- 3) Simulación M/M/1 ----------
function simulate_mm1(λ::Float64, μ::Float64, n::Int; seed::Integer=0)
    @assert λ > 0 && μ > 0 && n > 0
    @assert λ < μ "Se requiere ρ=λ/μ<1 para régimen estable"
    rng = seed == 0 ? Random.GLOBAL_RNG : MersenneTwister(seed)

    inter = randexp(rng, n) ./ λ
    serv  = randexp(rng, n) ./ μ

    arr    = cumsum(inter)
    start  = similar(arr)
    finish = similar(arr)
    wait   = similar(arr)
    system = similar(arr)

    # primer cliente
    start[1]  = arr[1]
    finish[1] = start[1] + serv[1]
    wait[1]   = 0.0
    system[1] = serv[1]

    @inbounds for i in 2:n
        start[i]  = max(arr[i], finish[i-1])
        wait[i]   = start[i] - arr[i]
        finish[i] = start[i] + serv[i]
        system[i] = finish[i] - arr[i]
    end

    cycle_time_mean = mean(system)
    # Proxy simple de WIP (para ilustración):
    wip_mean        = mean((finish .>= arr) .*(1.0))
    throughput      = n / (finish[end] - arr[1])

    return (; arr, start, finish, serv, wait, system,
             cycle_time_mean, wip_mean, throughput)
end

# ---------- 4) Correlación móvil optimizada y multihilo ----------
@inline function _mean_window(pref::AbstractVector{<:Real}, i::Int, w::Int)
    s = pref[i] - (i > w ? pref[i-w] : 0.0)
    return s / w
end

function rolling_corr_threads(x::AbstractVector{<:Real},
                              y::AbstractVector{<:Real},
                              w::Int)
    @assert length(x) == length(y)
    n = length(x); @assert w ≥ 2 && w ≤ n
    m = n - w + 1
    xf = Float64.(x); yf = Float64.(y)

    sx  = cumsum(xf);  sy  = cumsum(yf)
    sxx = cumsum(xf.^2); syy = cumsum(yf.^2)
    sxy = cumsum(xf .* yf)

    out = Vector{Float64}(undef, m)

    Threads.@threads for i in 1:m
        j = i + w - 1
        ex  = _mean_window(sx,  j, w)
        ey  = _mean_window(sy,  j, w)
        exx = _mean_window(sxx, j, w)
        eyy = _mean_window(syy, j, w)
        exy = _mean_window(sxy, j, w)

        vx  = max(exx - ex^2, 0.0)
        vy  = max(eyy - ey^2, 0.0)
        cov = exy - ex*ey

        out[i] = cov / sqrt(vx*vy + eps())
    end
    return out
end

# ---------- 5) Demostración del caso de estudio ----------
function main()
    println("== Caso: Estación de empaque (M/M/1) ==")
    scenarios = [(λ=0.6, μ=1.2), (λ=0.9, μ=1.2), (λ=1.05, μ=1.2)]
    for s in scenarios
        sim = simulate_mm1(s.λ, s.μ, 20_000; seed=42)
        W_sim = mean(sim.system)
        W_th  = 1/(s.μ - s.λ)
        L_sim = s.λ * W_sim
        L_th  = s.λ * W_th
        ρ = s.λ/s.μ
        println("λ=$(s.λ), μ=$(s.μ), ρ=$(round(ρ,digits=3))",
                " | W_sim≈$(round(W_sim,3)) vs W_th=$(round(W_th,3))",
                " | L_sim≈$(round(L_sim,3)) vs L_th=$(round(L_th,3))")
    end
    # Validación empírica con OLS
    println("\n== Validación OLS: W ~ 1/(μ-λ) ==")
    data = [(λ, μ) for μ in 1.1:0.1:1.6 for λ in 0.5:0.1:(μ-0.05)]
    z = Float64[]; W = Float64[]
    for (λ, μ) in data
        sim = simulate_mm1(λ, μ, 15_000; seed=7)
        push!(z, 1/(μ-λ))
        push!(W, mean(sim.system))
    end
    X = hcat(ones(length(z)), z)
    ols_fit = ols(X, W)
    println("β̂ = ", round.(ols_fit.β, digits=4), "  |  R² = ", round(ols_fit.r2, digits=5))

    # Series por minuto para correlación móvil
    println("\n== Correlación móvil WIP–throughput (multihilo) ==")
    sim = simulate_mm1(0.9, 1.2, 20_000; seed=2025)
    T = ceil(Int, sim.finish[end])
    through_min = zeros(Int, T)
    for f in sim.finish
        t = ceil(Int, f); if t<=T; through_min[t] += 1; end
    end
    wip_min = zeros(Int, T)
    @inbounds for i in eachindex(sim.arr)
        a = ceil(Int, sim.arr[i]); b = ceil(Int, sim.finish[i])
        a = max(a,1); b = min(b,T)
        for t in a:b
            wip_min[t] += 1
        end
    end
    w = 60  # 60 minutos
    r = rolling_corr_threads(wip_min, through_min, w)
    println("Hilos activos: ", Threads.nthreads(),
            " | Ventana=", w, " | Corr media=", round(mean(r), digits=3))
end

# Ejecutar si es script
abspath(PROGRAM_FILE) == @__FILE__ && main()
