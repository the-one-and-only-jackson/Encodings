using Flux
using Flux.Optimisers: AbstractRule, @lazy, @..

@kwdef struct SFAdamW <: AbstractRule
    eta::Float64 = 1e-3
    beta::NTuple{2, Float64} = (0.9, 0.999)
    lambda::Float64 = 0.0
    epsilon::Float64 = 1e-8
    warmup::Int = 0
end

mutable struct SFAdamWState{A<:AbstractArray}
    const rms_avg::A
    const base_params::A
    const eval_params::A
    lr_sos::Float64
    t::Int
end

function Optimisers.init(o::SFAdamW, parameters::AbstractArray) 
    return SFAdamWState(zero(parameters), copy(parameters), copy(parameters), 0.0, 0)
end

function Optimisers.apply!(o::SFAdamW, state::SFAdamWState{A}, parameters::A, gradient::A) where A
    (; rms_avg, base_params, eval_params, lr_sos, t) = state
    T = eltype(A)
    beta, epsilon, lambda = T.(o.beta), T(o.epsilon), T(o.lambda)

    state.t += 1
    lr_64 = o.eta * sqrt(1 - o.beta[2] ^ state.t) * min(1, state.t / o.warmup) 
    state.lr_sos += lr_64 ^ 2
    lr = T(lr_64)
    c = T(lr_64 ^ 2 / state.lr_sos)
    
    # RMSProp update w/ weight decay
    @. rms_avg = beta[2] * rms_avg + (1 - beta[2]) * abs2(gradient)
    @. base_params -= lr * gradient / (sqrt(rms_avg) + epsilon) 
    @. base_params -= lr * lambda * parameters
    @. eval_params = (1 - c) * eval_params + c * base_params

    # update will be parameters -= modified_gradient
    new_parameters = @lazy (1 - beta[1]) * base_params + beta[1] * eval_params
    modified_gradient = @lazy parameters - new_parameters

    return state, modified_gradient
end

function Base.show(io::IO, o::SFAdamW)
    str = "SFAdamW(eta=$(o.eta), beta=$(o.beta), lambda=$(o.lambda), \
    epsilon=$(o.epsilon), warmup =$(o.warmup))"

    print(io, str)
end

function set_inference!(model, opt)
    for (path, params) in Flux.trainables(model; path=true)
        opt_leaf = Flux.Functors.getkeypath(opt, path)
        _set_inference!(params, opt_leaf)
    end
    return
end

_set_inference!(_, _) = nothing

function _set_inference!(params, opt_leaf::SFAdamW)
    params .= leaf.state.eval_params
    return
end

function set_train!(model, opt)
    for (path, params) in Flux.trainables(model; path=true)
        opt_leaf = Flux.Functors.getkeypath(opt, path)
        _set_train!(params, opt_leaf)
    end
    return
end

_set_train!(_, _) = nothing

function _set_train!(params::AbstractArray{T}, opt_leaf::SFAdamW) where T
    (; base_params, eval_params) = opt_leaf.state
    beta_1 = T(leaf.rule.beta[1])
    @. params = (1 - beta_1) * base_params + beta_1 * eval_params
    return
end

#=
# 2 layer mlp, flux vs custom speed?

struct SFAdamW_Params
    eta::Float64
    beta_1::Float64
    beta_2::Float64
    lambda::Float64
    epsilon::Float64
    warmup::Int
end

mutable struct SFAdamW{A<:AbstractArray}
    const rms_avg::A
    const base_params::A
    const eval_params::A
    const train_params::A
    t::Int
end

function SFAdamW(params::AbstractArray)
    return SFAdamW(zero(params), copy(params), copy(params), copy(params), 0)
end

struct SF_MLP{A,F}
    weight::Vector{SFAdamW{A}}
    bias::Vector{SFAdamW{A}}
    activation::F
end

function step!()

end
=#
