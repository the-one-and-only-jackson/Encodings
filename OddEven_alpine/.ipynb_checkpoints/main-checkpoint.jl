using Pkg
Pkg.activate("ML"; shared=true)

using Flux, CUDA
using ProgressMeter
using UnicodePlots, Plots
using BSON

using Flux: DataLoader
using Flux.Losses: logitcrossentropy, crossentropy

includet("OddEven.jl")
using .OddEvenProblem: collect_data

includet("cgf.jl")
includet("schedule_free.jl")

struct TrainStruct{D1,D2,M,O,L,I}
    train_data::D1
    test_data::D2
    model::M
    opt::O
    loss::L
    info::I
end

function train!(sys::TrainStruct, n_epochs::Integer; warmup=0, lr=1e-3) 
    (; train_data, test_data, model, opt, loss, info) = sys

    train_loss = get!(info, "train loss", Float32[])
    test_loss = get!(info, "test loss", Float32[])

    set_train!(sys.model, sys.opt)

    prog = Progress(n_epochs)
    time_start = time()

    batch_idx = 0

    for epoch in 1:n_epochs
        for x in train_data
            batch_idx += 1
            if warmup > 0 && batch_idx <= warmup
                Flux.adjust!(opt, lr * batch_idx / warmup)
            end

            batch_loss, grads = Flux.withgradient(m->loss(m,x), model)
            Flux.update!(opt, model, grads[1])
            push!(train_loss, batch_loss)
        end
        
        set_inference!(sys.model, sys.opt)
        push!(test_loss, mean(loss(model, x) for x in test_data))
        set_train!(sys.model, sys.opt)

        next!(prog; showvalues=[
            ("Test loss", test_loss[end]),
            ("Time", time()-time_start)
        ])
    end

    set_inference!(sys.model, sys.opt)

    return sys
end

function autoencoder(;
    n_cgf = 4,
    batchsize = 4096,
    test_batchsize = 4096,
    Nx = 50,
    n_frame = 15,
    n_train = 700_000,
    n_test = 300_000,
    n_hidden = 256,
    device = gpu,
    activation = tanh,
    n_layers = 2,
    opt = SFAdamW(eta=3e-2, beta=(0.99,0.99), lambda=1e-3, warmup=10_000),
    )

    train_data = collect_data(; n_point=n_train, n_frame, N=Nx, seed=0)
    test_data = collect_data(; n_point=n_test, n_frame, N=Nx, seed=1)

    train_dataloader = DataLoader(
        device(train_data); 
        shuffle=true, partial=false, batchsize
    )  

    test_dataloader = DataLoader(
        device(test_data);
        shuffle=true, partial=false, batchsize=test_batchsize
    )

    model = Chain(
        FixedCGF(train_dataloader.data, n_cgf),
        Dense(n_cgf=>n_hidden, activation),
        [Dense(n_hidden=>n_hidden,activation) for _ in 1:n_layers-1]...,
        Dense(n_hidden=>Nx),
    ) |> device

    loss(model, x) = logitcrossentropy(model(x), x) - crossentropy(x,x)

    info = Dict{String, Any}()

    return TrainStruct(
        train_dataloader,
        test_dataloader,
        model, 
        Flux.setup(opt, model), 
        loss, 
        info
    )
end

function alpha_filter(x::AbstractVector, alpha::Real=0.01)
    T = float(eltype(x))
    
    y = similar(x, T)
    y[1] = x[1]

    a = T(alpha)
    b = 1 - a

    for i in 2:length(y)
        @inbounds y[i] = a * x[i] + b * y[i-1]
    end

    return y
end

struct_to_dict(s) = Dict(key=>getfield(s,key) for key in propertynames(s))

# notes
# with minmization and transform - eat=3e-2, beta=(0.99,0.99), warmup=10_000
# minimize the condition number??
# scale cgf output by
#   using LinearAlgebra: cholesky, cond
#   alpha = argmin lowest condition number of cov_cgf # later A = t' * alpha_mat * x
#   A = alpha * range(-1,1,length=Nx) * range(-1,1,length=Ncgf)'
#   p = reshape(p, Nx, 1, :)
#   cgf = dropdims(logsumexp(A .+ log.(p); dims=1); dims=1)
#   cov_cgf = cov(cgf; dims=2)
#   c = cholesky(cov_cgf; check=false)
#   inv(c.L)

function run_exp()
    epochs = 300
    for eta in (1e-3, 3e-3)
        plt = lineplot(; xlim=(0, epochs), ylim=(-2.5,0.5), width=120, height=45)
        for warmup in (50_000, 100_000, 150_000)
            sys = autoencoder(
                opt = SFAdamW(; eta, beta=(0.9, 0.999), lambda=0.0, warmup),
            )
            train!(sys, epochs)
            y = sys.info["test loss"]
            x = 1:length(y)
            lineplot!(plt, x, log10.(y)) |> display
        end
    end
    # bson("model.bson", model=cpu(sys.model))
    # bson("info.bson", sys.info)
    # make_plots(sys.info)
    return
end


function make_plots(info)
    log_loss = log10.(info["train loss"] .+ eps(Float32))
    
    lineplot(log_loss; 
        xlim = (0, length(log_loss)), 
        ylim = (floor(minimum(log_loss)), ceil(maximum(log_loss))), 
        width = 120,
        height = 45
    ) |> display
   
    plt = plot(info["test loss"];
        label = nothing,
        title = "Exact Belief CGF Autoencoder",
        xlabel = "Epochs",
        ylabel = "KL Divergence",
        xlim = (0, length(info["test loss"])),
        ylim = 10.0 .^ (-2.5, 0.5),
        yticks = 10.0 .^ (-2:0),
        yaxis = :log,
        foreground_color = :white,
        background_color = :transparent,
        dpi = 500,
        thickness_scaling = 1.5,
        linewidth = 2,
    )

    Plots.savefig(plt, "figures/test_loss.png")

    return
end
