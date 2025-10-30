using LinearAlgebra
using Statistics
using Plots

# Jacobi implementation
function jacobi(a::Matrix{T}, n::Int=size(a,1)) where T<:Real
    v = Matrix{T}(I, n, n)
    d = diag(a)
    b = copy(d)
    z = zeros(T, n)
    nrot = 0
    
    for i in 1:50
        sm = sum(abs(a[ip,iq]) for ip in 1:n-1 for iq in ip+1:n)
        sm == 0 && return (d, v, nrot)
        
        tresh = i < 4 ? 0.2 * sm / n^2 : 0.0
        
        for ip in 1:n-1, iq in ip+1:n
            g = 100 * abs(a[ip,iq])
            
            if i > 4 && abs(d[ip]) + g == abs(d[ip]) && abs(d[iq]) + g == abs(d[iq])
                a[ip,iq] = 0
            elseif abs(a[ip,iq]) > tresh
                h = d[iq] - d[ip]
                
                t = if abs(h) + g == abs(h)
                    a[ip,iq] / h
                else
                    θ = 0.5 * h / a[ip,iq]
                    t = 1 / (abs(θ) + sqrt(1 + θ^2))
                    θ < 0 ? -t : t
                end
                
                c = 1 / sqrt(1 + t^2)
                s = t * c
                τ = s / (1 + c)
                h = t * a[ip,iq]
                
                z[ip] -= h
                z[iq] += h
                d[ip] -= h
                d[iq] += h
                a[ip,iq] = 0
                
                for j in 1:ip-1
                    g, h = a[j,ip], a[j,iq]
                    a[j,ip] = g - s * (h + g * τ)
                    a[j,iq] = h + s * (g - h * τ)
                end
                
                for j in ip+1:iq-1
                    g, h = a[ip,j], a[j,iq]
                    a[ip,j] = g - s * (h + g * τ)
                    a[j,iq] = h + s * (g - h * τ)
                end
                
                for j in iq+1:n
                    g, h = a[ip,j], a[iq,j]
                    a[ip,j] = g - s * (h + g * τ)
                    a[iq,j] = h + s * (g - h * τ)
                end
                
                for j in 1:n
                    g, h = v[j,ip], v[j,iq]
                    v[j,ip] = g - s * (h + g * τ)
                    v[j,iq] = h + s * (g - h * τ)
                end
                
                nrot += 1
            end
        end
        
        b .+= z
        d .= b
        z .= 0
    end
    
    error("Too many iterations in jacobi")
end

# Householder tridiagonalization
function tred2(a::Matrix{T}) where T<:Real
    n = size(a, 1)
    d = zeros(T, n)
    e = zeros(T, n)
    
    for i in n:-1:2
        l = i - 1
        h = zero(T)
        scale = zero(T)
        
        if l > 1
            # Compute scale
            for k in 1:l
                scale += abs(a[i,k])
            end
            
            if scale == 0
                e[i] = a[i,l]
            else
                # Use scaled a's for transformation
                for k in 1:l
                    a[i,k] /= scale
                    h += a[i,k]^2
                end
                
                f = a[i,l]
                g = -sign(f) * sqrt(h)
                e[i] = scale * g
                h -= f * g
                a[i,l] = f - g
                f = zero(T)
                
                for j in 1:l
                    a[j,i] = a[i,j] / h
                    g = zero(T)
                    
                    # Form element of A·u
                    for k in 1:j
                        g += a[j,k] * a[i,k]
                    end
                    for k in j+1:l
                        g += a[k,j] * a[i,k]
                    end
                    
                    e[j] = g / h
                    f += e[j] * a[i,j]
                end
                
                hh = f / (h + h)
                
                # Form q and reduce a
                for j in 1:l
                    f = a[i,j]
                    g = e[j] - hh * f
                    e[j] = g
                    
                    for k in 1:j
                        a[j,k] -= f * e[k] + g * a[i,k]
                    end
                end
            end
        else
            e[i] = a[i,l]
        end
        d[i] = h
    end
    
    d[1] = 0
    e[1] = 0
    
    # Accumulate transformation matrices
    for i in 1:n
        l = i - 1
        if d[i] != 0
            for j in 1:l
                g = zero(T)
                for k in 1:l
                    g += a[i,k] * a[k,j]
                end
                for k in 1:l
                    a[k,j] -= g * a[k,i]
                end
            end
        end
        d[i] = a[i,i]
        a[i,i] = 1
        for j in 1:l
            a[i,j] = 0
            a[j,i] = 0
        end
    end
    
    return d, e, a
end

# QL algorithm with implicit shifts
function tqli!(d::Vector{T}, e::Vector{T}, z::Matrix{T}) where T<:Real
    n = length(d)
    
    # Renumber elements of e
    for i in 2:n
        e[i-1] = e[i]
    end
    e[n] = 0
    
    for l in 1:n
        iter = 0
        while true
            # Look for small subdiagonal element
            m = l
            for m_test in l:n-1
                dd = abs(d[m_test]) + abs(d[m_test+1])
                if abs(e[m_test]) + dd == dd
                    m = m_test
                    break
                end
                m = m_test + 1
            end
            
            if m == l
                break
            end
            
            iter >= 30 && error("Too many iterations in tqli")
            iter += 1
            
            # Form shift
            g = (d[l+1] - d[l]) / (2 * e[l])
            r = sqrt(g^2 + 1)
            g = d[m] - d[l] + e[l] / (g + copysign(r, g))
            s = 1
            c = 1
            p = 0
            
            for i in m-1:-1:l
                f = s * e[i]
                b = c * e[i]
                r = sqrt(f^2 + g^2)
                e[i+1] = r
                
                if r == 0
                    d[i+1] -= p
                    e[m] = 0
                    break
                end
                
                s = f / r
                c = g / r
                g = d[i+1] - p
                r = (d[i] - g) * s + 2 * c * b
                p = s * r
                d[i+1] = g + p
                g = c * r - b
                
                # Form eigenvectors
                for k in 1:n
                    f = z[k,i+1]
                    z[k,i+1] = s * z[k,i] + c * f
                    z[k,i] = c * z[k,i] - s * f
                end
            end
            
            d[l] -= p
            e[l] = g
            e[m] = 0
        end
    end
end

# Combined Householder QR method
function householder_qr(a::Matrix{T}) where T<:Real
    n = size(a, 1)
    d, e, z = tred2(copy(a))
    tqli!(d, e, z)
    return d, z
end

# Benchmark function
function benchmark_eigensolvers(sizes, n_trials=10)
    results = Dict(
        :sizes => sizes,
        :jacobi_times => [],
        :householder_times => [],
        :builtin_times => [],
        :jacobi_errors => [],
        :householder_errors => [],
        :builtin_errors => [],
        :jacobi_time_std => [],
        :householder_time_std => [],
        :builtin_time_std => [],
        :jacobi_error_std => [],
        :householder_error_std => [],
        :builtin_error_std => []
    )
    
    for n in sizes
        println("Testing size $n...")
        
        jacobi_times = Float64[]
        householder_times = Float64[]
        builtin_times = Float64[]
        jacobi_errs = Float64[]
        householder_errs = Float64[]
        builtin_errs = Float64[]
        
        for trial in 1:n_trials
            # Generate random symmetric matrix
            M = randn(n, n)
            A = (M + M') / 2
            
            # Reference solution
            A_ref = copy(A)
            d_ref = sort(eigvals(Symmetric(A_ref)))
            
            # Test Jacobi
            A_jacobi = copy(A)
            t_jacobi = @elapsed begin
                d_jacobi, v_jacobi, _ = jacobi(A_jacobi)
            end
            push!(jacobi_times, t_jacobi)
            d_jacobi_sorted = sort(d_jacobi)
            err_jacobi = maximum(abs.(d_jacobi_sorted .- d_ref) ./ (abs.(d_ref) .+ 1e-10))
            push!(jacobi_errs, err_jacobi)
            
            # Test Householder QR
            A_house = copy(A)
            t_house = @elapsed begin
                d_house, v_house = householder_qr(A_house)
            end
            push!(householder_times, t_house)
            d_house_sorted = sort(d_house)
            err_house = maximum(abs.(d_house_sorted .- d_ref) ./ (abs.(d_ref) .+ 1e-10))
            push!(householder_errs, err_house)
            
            # Test built-in
            A_builtin = copy(A)
            t_builtin = @elapsed begin
                d_builtin = eigvals(Symmetric(A_builtin))
            end
            push!(builtin_times, t_builtin)
            d_builtin_sorted = sort(d_builtin)
            err_builtin = maximum(abs.(d_builtin_sorted .- d_ref) ./ (abs.(d_ref) .+ 1e-10))
            push!(builtin_errs, err_builtin)
        end
        
        # Store statistics
        push!(results[:jacobi_times], mean(jacobi_times))
        push!(results[:householder_times], mean(householder_times))
        push!(results[:builtin_times], mean(builtin_times))
        push!(results[:jacobi_errors], mean(jacobi_errs))
        push!(results[:householder_errors], mean(householder_errs))
        push!(results[:builtin_errors], mean(builtin_errs))
        
        push!(results[:jacobi_time_std], std(jacobi_times))
        push!(results[:householder_time_std], std(householder_times))
        push!(results[:builtin_time_std], std(builtin_times))
        push!(results[:jacobi_error_std], std(jacobi_errs))
        push!(results[:householder_error_std], std(householder_errs))
        push!(results[:builtin_error_std], std(builtin_errs))
    end
    
    return results
end

# Run benchmark
println("Starting benchmark...")
sizes = [5, 10, 15, 20, 25, 30, 40, 50, 100, 200]
results = benchmark_eigensolvers(sizes, 100)

# Create plots
println("\nGenerating plots...")
println("Data ranges:")
println("  Jacobi errors: $(extrema(results[:jacobi_errors]))")
println("  Householder errors: $(extrema(results[:householder_errors]))")
println("  Built-in errors: $(extrema(results[:builtin_errors]))")
println("  Jacobi times: $(extrema(results[:jacobi_times]))")
println("  Householder times: $(extrema(results[:householder_times]))")
println("  Built-in times: $(extrema(results[:builtin_times]))")

# Replace zeros with small value for log plot
jacobi_err_plot = max.(results[:jacobi_errors], 1e-16)
householder_err_plot = max.(results[:householder_errors], 1e-16)
builtin_err_plot = max.(results[:builtin_errors], 1e-16)

# Error plot
p1 = plot(
    results[:sizes], jacobi_err_plot,
    yerr=results[:jacobi_error_std],
    label="Jacobi",
    marker=:circle,
    markersize=6,
    linewidth=2,
    yscale=:log10,
    xlabel="Velikost matrike",
    ylabel="Maksimalna relativna napaka",
    title="Napaka lastnih vrednost v primerjavi s velikostjo matrike",
    legend=:topleft,
    grid=true,
    size=(800, 500),
    ylims=(1e-17, 1e-9)
)

plot!(p1,
    results[:sizes], householder_err_plot,
    yerr=results[:householder_error_std],
    label="Householder QR",
    marker=:diamond,
    markersize=6,
    linewidth=2
)

savefig(p1, "eigenvalue_error.pdf")
println("Error plot saved as 'eigenvalue_error.png'")

# Time plot
p2 = plot(
    results[:sizes], results[:jacobi_times] .* 1000,
    yerr=results[:jacobi_time_std] .* 1000,
    label="Jacobi",
    marker=:circle,
    markersize=6,
    linewidth=2,
    yscale=:log10,
    xlabel="Velikost matrike",
    ylabel="Čas (ms)",
    title="Računski čas v primerjavi s velikostjo matrike",
    legend=:topleft,
    grid=true,
    size=(800, 500)
)

plot!(p2,
    results[:sizes], results[:householder_times] .* 1000,
    yerr=results[:householder_time_std] .* 1000,
    label="Householder QR",
    marker=:diamond,
    markersize=6,
    linewidth=2
)

plot!(p2,
    results[:sizes], results[:builtin_times] .* 1000,
    yerr=results[:builtin_time_std] .* 1000,
    label="Built-in (eigen)",
    marker=:square,
    markersize=6,
    linewidth=2
)

savefig(p2, "eigenvalue_time.pdf")
println("Time plot saved as 'eigenvalue_time.png'")

# Print summary statistics
println("\n" * "="^70)
println("SUMMARY STATISTICS")
println("="^70)
for (i, n) in enumerate(results[:sizes])
    println("\nMatrix size: $n × $n")
    println("  Jacobi:")
    println("    Time:  $(round(results[:jacobi_times][i]*1000, digits=3)) ± $(round(results[:jacobi_time_std][i]*1000, digits=3)) ms")
    println("    Error: $(round(results[:jacobi_errors][i], sigdigits=3)) ± $(round(results[:jacobi_error_std][i], sigdigits=3))")
    println("  Householder QR:")
    println("    Time:  $(round(results[:householder_times][i]*1000, digits=3)) ± $(round(results[:householder_time_std][i]*1000, digits=3)) ms")
    println("    Error: $(round(results[:householder_errors][i], sigdigits=3)) ± $(round(results[:householder_error_std][i], sigdigits=3))")
    println("  Built-in:")
    println("    Time:  $(round(results[:builtin_times][i]*1000, digits=3)) ± $(round(results[:builtin_time_std][i]*1000, digits=3)) ms")
    println("    Error: $(round(results[:builtin_errors][i], sigdigits=3)) ± $(round(results[:builtin_error_std][i], sigdigits=3))")
    speedup_j = results[:jacobi_times][i] / results[:builtin_times][i]
    speedup_h = results[:householder_times][i] / results[:builtin_times][i]
    println("  Speedup (Built-in vs Jacobi): $(round(speedup_j, digits=2))x")
    println("  Speedup (Built-in vs Householder): $(round(speedup_h, digits=2))x")
end
println("="^70)
