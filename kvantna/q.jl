using SparseArrays
using LinearAlgebra
using SpecialPolynomials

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
    return λ * create_q4_matrix(n) .+ create_q0_matrix(n)
end

w(x) = exp(-x^2/2)

function harmonic_basis(n)
	h = basis(Hermite, n)
	return inv(sqrt(2^n * factorial(n) * sqrt(pi))) * h
end

# GRAF 1: Odvisnost prvih 10 lastnih vrednosti od λ
println("Računam graf 1: Odvisnost energij od λ...")
λ_values = range(0, 1, length=50)
n_states = 10
n_basis = 40  # Velikost baze za diagonalizacijo

# Shranjevanje lastnih vrednosti
eigenvalues_vs_lambda = zeros(length(λ_values), n_states)

for (i, λ) in enumerate(λ_values)
    H = create_matrix(λ, n_basis)
    evals = eigvals(Matrix(H))
    eigenvalues_vs_lambda[i, :] = sort(real(evals))[1:n_states]
end

# Izris prvega grafa
p1 = plot(xlabel="λ",
          ylabel="Energija (v enotah ℏω)",
          title="Lastne energije anharmonskega oscilatorja",
          legend=:topleft,
          size=(800, 600))

# Najprej narišemo anharmonske energije (polne črte)
for i in 1:n_states
    plot!(p1, λ_values, eigenvalues_vs_lambda[:, i],
          label="\$E_n\$=$(i-1)",
          linewidth=2)
end

# Nato dodamo harmonske energije (črtkane črte) - E_n = n + 1/2
for i in 1:n_states
    E_harmonic = (i-1) + 0.5
    plot!(p1, λ_values, fill(E_harmonic, length(λ_values)),
          linestyle=:dash,
          linewidth=1.5,
          label="",
          color=i)  # Ista barva kot anharmonska energija
end

savefig("lastne_energije.pdf")
# GRAF 2: Konvergenca lastnih vrednosti z velikostjo matrike
println("Računam graf 2: Konvergenca z velikostjo matrike...")
matrix_sizes = 30:5:100
n_energies = 30  # Prvih 5 energijskih stanj
λ_fixed = 0.5  # Fiksna vrednost λ

eigenvalues_vs_size = zeros(length(matrix_sizes), n_energies)

for (i, n) in enumerate(matrix_sizes)
    H = create_matrix(λ_fixed, n)
    evals = eigvals(Matrix(H))
    eigenvalues_vs_size[i, :] = sort(real(evals))[1:n_energies]
end

# Izris drugega grafa
p2 = plot(matrix_sizes, eigenvalues_vs_size[:, end-5:end],
          xlabel="Velikost matrike n",
          ylabel="Energija (v enotah ℏω)",
          title="Konvergenca lastnih vrednosti (λ=$λ_fixed)",
          label=reshape(["\$E_n\$=$(i-1)" for i in 1:n_energies][end-5:end], 1, :),
          linewidth=2,
          marker=:circle,
          legend=:right,
          size=(800, 600))

savefig("konvergenca_vrednost.pdf")
println("Grafi shranjeni v 'anharmonic_oscillator_analysis.png'")

# Izpis nekaj numeričnih rezultatov
println("\n=== Rezultati ===")
println("Pri λ=0 (harmonski oscilator):")
for i in 1:5
    println("  E$(i-1) = $(round(eigenvalues_vs_lambda[1, i], digits=4))")
end

println("\nPri λ=1 (anharmonski oscilator):")
for i in 1:5
    println("  E$(i-1) = $(round(eigenvalues_vs_lambda[end, i], digits=4))")
end
