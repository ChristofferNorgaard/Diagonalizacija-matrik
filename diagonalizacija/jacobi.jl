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
end

using LinearAlgebra
using Test

@testset "Jacobi Eigenvalue Tests" begin
    
    @testset "3x3 Symmetric Matrix" begin
        A = [4.0 -1.0 1.0; 
             -1.0 3.0 -2.0; 
             1.0 -2.0 3.0]
        
        d, v, nrot = jacobi(copy(A))
        
        # Check eigenvalues match Julia's built-in
        d_ref = eigvals(Symmetric(A))
        @test sort(d) ≈ sort(d_ref) atol=1e-10
        
        # Check eigenvectors are orthonormal
        @test v' * v ≈ I atol=1e-10
        
        # Check A*v = v*D
        D = Diagonal(d)
        @test A * v ≈ v * D atol=1e-10
        
        println("3x3 test: converged in $nrot rotations")
    end
    
    @testset "Diagonal Matrix" begin
        A = Diagonal([1.0, 2.0, 3.0, 4.0])
        d, v, nrot = jacobi(Matrix(copy(A)))
        
        @test sort(d) ≈ [1.0, 2.0, 3.0, 4.0]
        @test nrot == 0  # Should converge immediately
        
        println("Diagonal test: converged in $nrot rotations")
    end
    
    @testset "5x5 Random Symmetric Matrix" begin
        n = 5
        M = randn(n, n)
        A = (M + M') / 2  # Make symmetric
        
        d, v, nrot = jacobi(copy(A))
        
        # Check against reference implementation
        d_ref = eigvals(Symmetric(A))
        @test sort(d) ≈ sort(d_ref) atol=1e-9
        
        # Verify orthonormality
        @test v' * v ≈ I atol=1e-9
        
        # Verify eigenvalue equation
        D = Diagonal(d)
        @test A * v ≈ v * D atol=1e-9
        
        println("5x5 random test: converged in $nrot rotations")
    end
    
    @testset "Identity Matrix" begin
        A = Matrix{Float64}(I, 4, 4)
        d, v, nrot = jacobi(copy(A))
        
        @test all(d .≈ 1.0)
        @test nrot == 0
        
        println("Identity test: converged in $nrot rotations")
    end
    
    @testset "Larger Matrix Performance" begin
        n = 20
        M = randn(n, n)
        A = (M + M') / 2
        
        d, v, nrot = jacobi(copy(A))
        
        d_ref = eigvals(Symmetric(A))
        @test sort(d) ≈ sort(d_ref) atol=1e-8
        
        println("20x20 test: converged in $nrot rotations")
    end
    
    @testset "Known Eigenvalues" begin
        # Matrix with known eigenvalues 1, 2, 3
        A = [2.0 -1.0 0.0;
             -1.0 2.0 -1.0;
             0.0 -1.0 2.0]
        
        d, v, nrot = jacobi(copy(A))
        
        # Eigenvalues should be 2-√2, 2, 2+√2
        expected = [2 - sqrt(2), 2.0, 2 + sqrt(2)]
        @test sort(d) ≈ sort(expected) atol=1e-10
        
        println("Known eigenvalues test: converged in $nrot rotations")
    end
    
end

println("\n✓ All tests passed!")
