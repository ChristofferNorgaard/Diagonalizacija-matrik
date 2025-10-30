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

function create_q0_matrix(n::Int)
    j = 0:n-1
    return sparse(j .+ 1, j .+ 1, j .+ 1/2, n, n)
end

function create_matrix(λ, n)
    return create_q4_matrix(n) .+ λ .* create_q0_matrix(n)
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
λ = 0.1
n_basis = 40  # Število baznih funkcij
n_states = 10  # Število lastnih stanj za prikaz

# Izračun lastnih vrednosti in vektorjev
H = create_matrix(λ, n_basis)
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

# Izračun lastnih funkcij za harmonski oscilator (λ=0)
H_harmonic = create_matrix(0.0, n_basis)
eigenvalues_harm, eigenvectors_harm = eigen(Matrix(H_harmonic))

# Sortiranje po energiji
sorted_indices_harm = sortperm(real(eigenvalues_harm))
eigenvalues_harm = real(eigenvalues_harm[sorted_indices_harm])
eigenvectors_harm = eigenvectors_harm[:, sorted_indices_harm]

# Izračun harmonskih lastnih funkcij v koordinatnem prostoru
wavefunctions_harm = zeros(length(x_range), n_states)

for i in 1:n_states
    ψ = zeros(length(x_range))
    for (k, x) in enumerate(x_range)
        for j in 1:n_basis
            ψ[k] += eigenvectors_harm[j, i] * harmonic_basis(j-1, x)
        end
    end
    wavefunctions_harm[:, i] = ψ
end

# Definicija potenciala V(x) = 0.5*x^2 + λ*x^4
V(x) = λ*x^2 + λ*x^4

# Izris
p = plot(xlabel="x", ylabel="ψ(x)", 
         title="Prvih $n_states lastnih stanj za anharmonski oscilator z λ=$λ",
         size=(900, 700), ylims=(0, 18),
         legend=:topright)

# Izris anharmonskih lastnih funkcij (polne črte)
for i in 1:n_states
    E = eigenvalues[i]
    # Normalizacija amplitude valovne funkcije za lepši prikaz (zmanjšana amplituda)
    ψ_normalized = wavefunctions[:, i] .* 1.2 .+ E
    plot!(p, x_range, ψ_normalized, linewidth=2, color=i, label="n=$(i-1)")
    
    # Dodaj vodoravno črto pri energiji
    plot!(p, x_range, fill(E, length(x_range)), 
          linestyle=:dash, linewidth=0.5, color=:gray, alpha=0.3, label="")
end

# Izris harmonskih lastnih funkcij (črtkane črte)
for i in 1:n_states
    E_harm = eigenvalues_harm[i]
    E_anh = eigenvalues[i]  # Uporabimo anharmonsko energijo za pozicioniranje
    # Harmonske funkcije črtkano, na anharmonski energiji za primerjavo
    ψ_harm_normalized = wavefunctions_harm[:, i] .* 1.2 .+ E_anh
    plot!(p, x_range, ψ_harm_normalized, linewidth=1.5, 
          linestyle=:dash, color=i, label="", alpha=0.7)
end

# Izris potenciala
V_values = [V(x) for x in x_range]
plot!(p, x_range, V_values, linewidth=3, color=:magenta, 
      label="V(x)", linestyle=:solid)

display(p)
savefig("eigenfunctions_anharmonic01.pdf")
println("Graf shranjen v 'eigenfunctions_anharmonic.pdf'")

# Izpis energij
println("\n=== Lastne energije ===")
for i in 1:n_states
    println("E$(i-1) = $(round(eigenvalues[i], digits=4))")
end
