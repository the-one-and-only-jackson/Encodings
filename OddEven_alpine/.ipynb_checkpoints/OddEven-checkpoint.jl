module OddEvenProblem

using Distributions
using Random: AbstractRNG, default_rng, Xoshiro
using Plots
using Printf

export collect_data

mutable struct OddEven{T<:AbstractFloat, RNG<:AbstractRNG}
    const N::Int
    const O::Matrix{T} # O[i,j] = p(o=i | s=j)
    const O_cdf::Matrix{T} # O_cdf[i,j] = sum(p(o=k | s=j) for k in 1:i)
    const log_O_T::Matrix{T} # log_O_T[i,j] = log p(o=j | s=i)
    const belief_logits::Vector{T}
    const rng::RNG
    state::Int
end

function OddEven(; N::Integer = 10, T = Float32, rng = default_rng())
    O = zeros(T, N, N) 

    for j in 1:N
        O[:, j] .= diff(cdf.(Normal(j, 1+N/3), 0:N))
        O[(iseven(j) ? 1 : 2) : 2 : N, j] .= 0
    end

    O_cdf = cumsum(O; dims=1)
    
    O ./= O_cdf[end, :]'
    O_cdf ./= O_cdf[end, :]'

    return OddEven(Int(N), O, O_cdf, log.(O'), zeros(T,N), rng, rand(rng, 1:N))
end

function reset!(x::OddEven)
    x.belief_logits .= 0
    x.state = rand(x.rng, 1:x.N)
    return
end

function step!(x::OddEven)
    # p(s | {o}) = p({o} | s) * p(s) / p({o})
    # p(s | {o}) = prod(p(o | s) for o in {o}) * p(s) / p({o})
    # log p(s | {o}) = sum(log p(o | s) for o in {o}) + log(p(s) / p({o}))

    o = something(findfirst(>=(rand(x.rng)), view(x.O_cdf, :, x.state)), 0)
    x.belief_logits .+= @view x.log_O_T[:, o]
    x.belief_logits .-= maximum(x.belief_logits)

    return
end

# NNlib.softmax! is allocating unnessisarily for vector in/out
function softmax!(out::AbstractVector{T}, x::AbstractVector{T}) where T
    max_ = @fastmath maximum(x)
    @assert isfinite(max_)
    @fastmath out .= exp.(x .- max_)
    out ./= sum(out)
    return out
end

# skip = [0, 14, 54] for N = [10, 50, 100]

function collect_data(; N=50, n_point=1_000_000, n_frame=15, p_thresh=0.99, seed=0)
    n_threads = Threads.nthreads()
    data = zeros(Float32, N, div(n_point, n_threads, RoundUp), n_threads)
    thresh = Float32(inv(p_thresh))
    seeds = rand(Xoshiro(seed), UInt, n_threads)

    Threads.@threads for k in axes(data, 3)
        oe = OddEven(; N, rng=Xoshiro(seeds[k]))

        for j in axes(data, 2)
            softmax!(view(data, :, j, k), oe.belief_logits)

            for _ in 1:n_frame
                step!(oe)
            end

            if sum(exp, oe.belief_logits) < thresh
                reset!(oe)
            end
        end
    end

    return reshape(data, N, :)
end

function test_val(; N=10, t_max=100_000, n_traj=1000, end_p=0.99)
    oe = OddEven(; N)
    y = zeros(Float32, n_traj)
    z = fill(t_max, n_traj)
    thresh = Float32(inv(end_p))

    for i in keys(y)
        reset!(oe)
        v = 0f0
        
        for t in 0:t_max
            a = argmax(oe.belief_logits)
            v += a == oe.state ? 0f0 : -1f0
            step!(oe)

            if sum(exp, oe.belief_logits) < thresh
                z[i] = t
                break
            end
        end

        y[i] = v
    end

    return y, z
end


function collect_data_old(; N = 50, traj_len = 500, n_traj = 1000, skip = 0)
    nthreads = Threads.nthreads()
    n_traj_thread = ceil(Int, n_traj / nthreads)
    
    belief = zeros(Float32, N, traj_len, n_traj_thread, nthreads)
    state = zeros(Int, n_traj_thread, nthreads)

    Threads.@threads for k in 1:nthreads
        oe = OddEven(; N)

        for j in 1:n_traj_thread
            reset!(oe)
            state[j,k] = oe.state

            for i in 1:traj_len
                softmax!(view(belief,:,i,j,k), oe.belief_logits)
                
                for _ in 1:skip+1
                    step!(oe)
                end
            end
        end
    end

    return reshape(belief, N, traj_len, :), reshape(state, :)
end

function seven_number_summary(data)
    sorted_data = sort!(data; dims=1)

    percentiles = [0.9785, 0.9113, 0.75, 0.5, 0.25, 0.0887, 0.0215]
    indicies = floor.(Int, size(sorted_data, 1) .* percentiles)
    summary = sorted_data[indicies, :]

    labels = map(x->@sprintf("%05.2fth percentile", x), 100 * percentiles)

    plt = plot(summary'; 
        dpi=500, 
        labels=reshape(labels, 1, :), 
        title="Seven Number Summary",
        xlim=(0, size(summary, 2)),
        ylim=(0, maximum(summary)),
        size=(711,400),
        linewidth=2,
        margin = 10 * Plots.px
    )

    return plt
end

function seven_number_summary_old(; N=50, traj_len=500, skip=0, mem_frac=0.5)
    GC.gc(true)

    n_traj = floor(Int, Sys.total_memory() / 4 / (N+1) / traj_len * mem_frac)
    println("N traj: ", n_traj)

    belief, state = collect_data(; N, traj_len, n_traj, skip)

    p_true = zeros(eltype(belief), size(belief,3), traj_len)
    for i in axes(p_true, 1)
        p_true[i, :] .= view(belief, state[i], :, i)
    end

    sorted_data = sort!(p_true; dims=1)

    percentiles = [0.9785, 0.9113, 0.75, 0.5, 0.25, 0.0887, 0.0215]
    indicies = floor.(Int, size(sorted_data, 1) .* percentiles)
    summary = sorted_data[indicies, :]

    t = range(start=1, step=1+skip, length=traj_len)

    labels = map(x->@sprintf("%05.2fth percentile", x), 100 * percentiles)

    plt = plot(t, summary'; 
        dpi=500, 
        labels=reshape(labels, 1, :), 
        legend=:bottomright,
        xlabel="Timestep",
        ylabel="P(state = true state | history)",
        title="Seven Number Summary - N = $N",
        xlim=(0, t[end]),
        ylim=(0, 1),
        size=(711,400),
        linewidth=2,
        margin = 10 * Plots.px
    )

    savefig(plt, "figures/new_summary_N_$N.png")

    return plt
end

function entropy_plots()
    plts = map(((10,0),(50,13),(100,50))) do (N, skip)
        beliefs = collect_data_old(; traj_len=700, n_traj=100_000, N, skip)[1]
        H = sum(p->ifelse(iszero(p), p, -p*log2(p)), beliefs; dims=1)
        plt = dropdims(H; dims=1) |> transpose |> copy |> seven_number_summary
        plot!(plt;
            title = "",
            xlabel = N == 100 ? "Normalized Timestep" : "",
            xaxis = :log,
            xlim = 10.0 .^ (0, 3),
            xminorticks = 9,
            ylabel = "N = $N",
            yaxis = :log2,
            ylim = 2.0 .^ (-2, 2),
            yticks = 2.0 .^ (-2:2:2),
            legend = nothing,
            foreground_color_subplot = :white,
            background_color_subplot = :transparent,
        )
    end
    
    labels = ["97.85" "91.13" "75.00" "50.00" "25.00" "08.87" "02.15"] .* "th percentile"
    p0 = plot((1:7)'; 
        legendfontsize=10,
        linewidth = 1.5,
        legend=:left, 
        frame=:none, 
        labels, 
        legend_background_color = :transparent,
        legend_foregrond_color = :transparent, 
        foreground_color_subplot = :transparent,
        background_color = :transparent,
        legend_font_color = :white,
        margin=-10Plots.px,
    )

    final_plot_transparent= plot(plts..., p0;
        size = (600, 600),
        layout = @layout([grid(3,1) a{0.3w}]),
        right_margin = 20Plots.px,
        bottom_margin = -10Plots.px,
        plot_title = "Entropy of the Belief [bits]",
        plot_titlefontcolor = :white,
        background_color = :transparent,
    )

    final_plot_black = plot(plts..., p0;
        size = (600, 600),
        layout = @layout([grid(3,1) a{0.3w}]),
        right_margin = 20Plots.px,
        bottom_margin = -10Plots.px,
        plot_title = "Entropy of the Belief [bits]",
        plot_titlefontcolor = :white,
        background_color = :black,
    )

    savefig(final_plot_transparent, "figures/entropy_transparent.png")
    savefig(final_plot_black, "figures/entropy_black.png")

    return
end

end
