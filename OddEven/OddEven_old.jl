module OddEven

using POMDPs, Random, POMDPTools
import Distributions: Normal, cdf
using Statistics: mean, std

export OddEvenPOMDP 

struct OddEvenPOMDP <: POMDP{Int, Int, Int}
    N::Int
    O::Array{Float32, 2}
end

function OddEvenPOMDP(N = 100)
    O = zeros(N,N)
    
    for i in 1:N
        bin_probs = diff(cdf.(Normal(i, max(i,N-i)/3+5), 0:N))
        bin_probs[1+isodd(i):2:N] .= 0
        O[:,i] .= bin_probs ./ sum(bin_probs)
    end
    
    return OddEvenPOMDP(N,O)
end

POMDPs.states(m::OddEvenPOMDP) = 1:m.N
POMDPs.initialstate(m::OddEvenPOMDP) = Uniform(1:m.N)
POMDPs.actions(m::OddEvenPOMDP) = 1:m.N
POMDPs.observations(m::OddEvenPOMDP) = 1:m.N
POMDPs.discount(m::OddEvenPOMDP) = 1.0
POMDPs.reward(m::OddEvenPOMDP, s, a) = s == a ? 0.0 : -1.0
POMDPs.observation(m::OddEvenPOMDP, sp) = SparseCat(observations(m), @view m.O[:, sp])

export test_eval

function test_eval(m::OddEvenPOMDP; n_steps=500, n_rollouts=1_000)
    results = zeros(n_rollouts)
    counts = zeros(UInt16, m.N)

    for j in 1:n_rollouts
        counts .= 0
        r = 0.0
        s = rand(initialstate(m))
        O = observation(m, s)

        for i in 0:n_steps-1
            a = max_likelihood_policy(m, counts)
            r += discount(m) ^ i * reward(m, s, a)
            counts[rand(O)] += 1
        end

        results[j] = r
    end

    println("Mean: ", mean(results), " +/- ", std(results)/sqrt(n_rollouts))
    println("Std: ", std(results))

    return
end

function max_likelihood_policy(m::OddEvenPOMDP, counts)
    return argmax(1:m.N) do j
        sum(i->loglikelihood(counts[i], m.O[i,j]), 1:m.N)
    end
end

loglikelihood(n, p) = iszero(n) ? zero(n) * zero(p) : n * log(p)

end


