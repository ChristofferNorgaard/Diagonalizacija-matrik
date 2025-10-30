using SparseArrays
using LinearAlgebra
using SpecialPolynomials
using Plots

function create_q4_matrix(n::Int)
    j = 0:n-1
    return sparse([j[1:end].+1; j[1:end-2].+3; j[1:end-4].+5; j[3:end].-1; j[5:end].-3],
           [j[1:end].+1; j[1:end-2].+1; j[1:end-4].+1; j[3:end].+1; j[5:end].+1],
           [0.75*(2j.^2 .+ 2j .+ 1); 
            0.5*sqrt.((j[1:end-2].+1).*(j[1:end-2].+2)).*(2j[1:end-2] .+ 3); 
            0.25*sqrt.((j[1:end-4].+1).*(j[1:end-4].+2).*(j[1:end-4].+3).*(j[1:end-4].+4)); 
            inv.(2*sqrt.((j[3:end]) .* (j[3:end] .- 1))).*j[3:end].*(2j[3:end].^2 .- 3j[3:end] .+ 1); 
            0.25*j[5:end].*(j[5:end].^3 .- 6j[5:end].^2 .+ 11j[5:end] .- 6)./sqrt.(j[5:end].*(j[5:end].-1).*(j[5:end].-2).*(j[5:end].-3))],
           n, n) 
end

function create_q2_matrix(n::Int)
    j = 0:n-1
    return sparse([j[1:end].+1; j[1:end-2].+3; j[3:end].-1],
           [j[1:end].+1; j[1:end-2].+1; j[3:end].+1],
           [0.5*(2j .+ 1); 0.5*sqrt.((j[1:end-2] .+ 1).*(j[1:end-2].+2)); 0.5*sqrt.((j[3:end]).*(j[3:end].-1));],
           n, n) 
end

function create_q0_matrix(n::Int)
    j = 0:n-1
    return sparse(j .+ 1, j .+ 1, j .+ 1/2, n, n)
end

function create_matrix(n)
    return create_q4_matrix(n) .- 2.5*create_q2_matrix(n) .+ 1/10 .* create_q0_matrix(n)
end

w(x) = exp(-x^2/2)

function harmonic_basis(n, x)
    # Stabilnejša verzija - izračunamo direktno vrednost
    h = basis(Hermite, n)
    # Uporabljamo logaritme za izogib overflow
    if n == 0
        log_norm = 0.5 * log(pi)
    else
        log_norm = 0.5 * (n * log(2) + sum(log(i) for i in 1:n) + 0.5 * log(pi))
    end
    norm = exp(-log_norm)
    return norm * h(x) * w(x)
end

# Parametri
n_basis = 40  # Število baznih funkcij
n_states = 10  # Število lastnih stanj za prikaz

# Izračun lastnih vrednosti in vektorjev
H = create_matrix(n_basis)
eigenvalues, eigenvectors = eigen(Matrix(H))

# Sortiranje po energiji
sorted_indices = sortperm(real(eigenvalues))
eigenvalues = real(eigenvalues[sorted_indices])
eigenvectors = eigenvectors[:, sorted_indices]

# Definicija koordinate x
x_range = range(-5, 5, length=300)

# Izračun lastnih funkcij v koordinatnem prostoru
wavefunctions = zeros(length(x_range), n_states)

for i in 1:n_states
    ψ = zeros(length(x_range))
    for (k, x) in enumerate(x_range)
        for j in 1:n_basis
            # Hermitova bazna funkcija
            ψ[k] += eigenvectors[j, i] * harmonic_basis(j-1, x)
        end
    end
    wavefunctions[:, i] = ψ
end

# Definicija potenciala V(x) = 0.5*x^2 + λ*x^4
V(x) = -2*x^2 + 1/10*x^4

# Izris
p = plot(xlabel="x", ylabel="ψ(x) / V(x)", 
         title="Prvih $n_states lastnih stanj za anharmonski oscilator z λ=$λ",
         size=(900, 700),
         legend=true)

# Izris lastnih funkcij (premaknjenih na njihove energijske nivoje)
for i in 1:n_states
    E = eigenvalues[i]
    # Normalizacija amplitude valovne funkcije za lepši prikaz (zmanjšana amplituda)
    ψ_normalized = wavefunctions[:, i] .* 0.3 .+ E
    plot!(p, x_range, ψ_normalized, linewidth=2, color=i, label="n=$(i-1)")
    
    # Dodaj vodoravno črto pri energiji
    plot!(p, x_range, fill(E, length(x_range)), 
          linestyle=:dash, linewidth=0.5, color=:gray, alpha=0.3, label="")
end

# Izris potenciala
V_values = [V(x) for x in x_range]
#plot!(p, x_range, V_values, linewidth=2, color=:magenta, 
#      label="V(x)", linestyle=:solid)

display(p)
savefig("eigenfunctions_special.pdf")
println("Graf shranjen v 'eigenfunctions_a.png'")

# Izpis energij
println("\n=== Lastne energije ===")
for i in 1:n_states
    println("E$(i-1) = $(round(eigenvalues[i], digits=4))")
end
