using LinearAlgebra: cond, cholesky, I
using Statistics: cov

struct CGF{T<:AbstractMatrix}
    t::T # size(t) = (dim_x, n_t)
end

Flux.@layer CGF trainable=(t,) 

(cgf::CGF)((x,p)) = cgf(x,p)

function (cgf::CGF)(x::AbstractMatrix, p::AbstractMatrix)
    p_transpose = reshape(p, size(p,1), 1, size(p,2))
    y = logsumexp(x' * cgf.t .+ log.(p_transpose .+ eps(Float32)); dims=1)
    return dropdims(y; dims=1)
end

function (cgf::CGF)(x::AbstractMatrix, p::AbstractVector)
    p_transpose = p'
    y = logsumexp(x' * cgf.t .+ log.(p_transpose .+ eps(Float32)); dims=1)
    return dropdims(y; dims=1)
end

# TODO implement batched x

struct FixedStateCGF{C<:CGF, S<:AbstractMatrix}
    cgf::C
    states::S
end

Flux.@layer FixedStateCGF trainable=(cgf,)

(net::FixedStateCGF)(p) = net.cgf(net.states, p)

# fixed states + t
struct FixedCGF{M<:AbstractMatrix}
    A::M # exp.(x' * t)
    B::M
end

Flux.@layer FixedCGF trainable=()

function FixedCGF(; n_x = 50, n_cgf = 64, rel_scale = 1)
    t = range(-1, 1, length = n_cgf)'
    x = range(-1, 1, length = n_x)'
    A = log(n_x) / rel_scale * x' * t
    A_32 = Float32.(A)
    return FixedCGF(A_32, convert(typeof(A_32), I(n_cgf)))
end

function (net::FixedCGF)(p)
    p_batch = reshape(p, size(p,1), 1, :)
    log_p = @fastmath log.(p_batch)
    y = logsumexp(net.A .+ log_p; dims=1)
    return net.B * dropdims(y; dims=1)
end

function cgf_analysis(batched_data::DataLoader, Ncgf, alpha)
    Nx, Ndata = size(batched_data.data)
    T = eltype(batched_data.data)

    x = range(-1, 1, length=Nx)'
    t = range(-1, 1, length=Ncgf)'
    A = convert(typeof(batched_data.data), alpha * x' * t)

    sum_cgf = similar(batched_data.data, Float64, Ncgf) .= 0

    for data in batched_data
        p = reshape(data, size(data,1), 1, size(data,2))
        exponent = A .+ log.(p)
        cgf = dropdims(logsumexp(exponent; dims=1); dims=1)
        sum_cgf .+= sum(cgf; dims=2)
    end

    mean_cgf = Float32.(sum_cgf / Ndata)
   
    sum_cov = cpu(similar(batched_data.data, Float64, (Ncgf, Ncgf)) .= 0)

    for data in batched_data
        p = reshape(data, size(data,1), 1, size(data,2))
        exponent = A .+ log.(p)
        cgf = dropdims(logsumexp(exponent; dims=1); dims=1)
        cgf .-= mean_cgf
        for col in eachcol(cpu(cgf))
            sum_cov .+= col * col'
        end
    end

    cov_cgf = Float32.(sum_cov / Ndata)

    return mean_cgf, cov_cgf
end

function FixedCGF(p_data::AbstractMatrix, Ncgf::Integer)
    Nx, Nbatch = size(p_data)
    T = eltype(p_data)
   
    t = range(-1, 1, length=Ncgf)'
    x = range(-1, 1, length=Nx)'
    A_bar = convert(typeof(p_data), x' * t)

    p_batch = reshape(p_data, Nx, 1, Nbatch)

    min_val = typemax(T)
    min_alpha = typemax(T)
    L = nothing

    for alpha in logrange(T(1e0), T(1e5), 41)
        exponent = alpha * A_bar .+ log.(p_batch)
        cgf = dropdims(logsumexp(exponent; dims=1); dims=1)
        cov_cgf = cov(cgf; dims=2)
        ch = cholesky(cov_cgf; check=false)
        val = cond(ch.L)
        
        if val < min_val
            min_val = val
            L = ch.L
            min_alpha = alpha
        end
    end

    A = min_alpha * A_bar
    B = convert(typeof(A_bar), inv(L))

    return FixedCGF(A, B)
end

