# This will contain necessary functions for activation-(partition)-based bound tightening
using JuMP
using Gurobi
using NeuralVerification # Just using for a lightweight neural network representation
using LazySets
using Combinatorics
using LinearAlgebra
using IntervalArithmetic
using Plots

function take_max(bounds::Hyperrectangle)
    """ given a set of pre-activation bounds, return post-activation bounds by taking max with 0
    """
    new_low = max.(low(bounds), 0.0)
    new_high = max.(high(bounds), 0.0)
    return Hyperrectangle(low=new_low, high=new_high) 
end

function compute_interval_bounds(layer::NeuralVerification.Layer, inputs::Vector{IntervalArithmetic.Interval{Float64}})
    """ compute interval bounds for a layer given interval inputs
    """
    n_nodes, n_inputs = size(layer.weights)
    @assert(n_inputs == length(inputs))
    outputs = Vector{IntervalArithmetic.Interval{Float64}}(undef, n_nodes)
    for i in 1:n_nodes
        W_row = layer.weights[i, :]
        b_i = layer.bias[i]
        println("W_row: ", W_row, " inputs: ", inputs, " b_i: ", b_i)
        println("W_row .* inputs: ", W_row .* inputs)
        outputs[i] = sum(W_row .* inputs) + b_i
    end
    return outputs
end
function compute_interval_bounds(net::NeuralVerification.Network, input_intervals::Vector{IntervalArithmetic.Interval{Float64}})
    """ compute interval bounds for a network given interval inputs
    """
    all_bounds = Vector{Vector{IntervalArithmetic.Interval{Float64}}}(undef, length(net.layers)+1)
    all_bounds[1] = input_intervals
    println("typeof(all_bounds): ", typeof(all_bounds))
    for (i, layer) in enumerate(net.layers)
        all_bounds[i+1] = compute_interval_bounds(layer, all_bounds[i])
    end
    println("typeof(all_bounds): ", typeof(all_bounds))
    println("all_bounds: ", all_bounds)
    return all_bounds::Vector{Vector{IntervalArithmetic.Interval{Float64}}}
end
function compute_interval_bounds(net::NeuralVerification.Network, domain::Hyperrectangle)
    """ compute interval bounds for a network given hyperrectangle input domain
    """
    input_intervals = [interval(low(domain)[i], high(domain)[i]) for i in 1:length(low(domain))]
    println("input intervals: $input_intervals")
    return intb_2_hb(compute_interval_bounds(net, input_intervals))
end
function intb_2_hb(int_bounds::Vector{Vector{IntervalArithmetic.Interval{Float64}}})
    """ convert interval bounds to hyperrectangle bounds
    """
    hbounds = []
    for layer_bounds in int_bounds
        lows = [inf(b) for b in layer_bounds]
        highs = [sup(b) for b in layer_bounds]
        @assert(all(lows .<= highs))
        push!(hbounds, Hyperrectangle(low=lows, high=highs))
    end
    return hbounds
end
function hb_2_intb(hbounds::Vector{<:Hyperrectangle})
    """ convert hyperrectangle bounds to interval bounds
    """
    int_bounds = []
    for layer_bounds in hbounds
        layer_int_bounds = [interval(low(layer_bounds)[i], high(layer_bounds)[i]) for i in 1:length(low(layer_bounds))]
        push!(int_bounds, layer_int_bounds)
    end
    return int_bounds
end

function compute_mip_bounds_2layer(net::NeuralVerification.Network, domain::Hyperrectangle)
    """ compute MIP bounds for a network given hyperrectangle input domain. specifically, consider two layers at a time.
    """
    bounds = []
    input_bounds = domain
   for (i,layer) in enumerate(net.layers[1:end-1])
       lows = []
       highs = []
       W_i = layer.weights
        b_i = layer.bias
        n_nodes_i, n_nodes_im1 = size(W_i)
        # first compute bounds for layer i
        bounds_i = intb_2_hb(compute_interval_bounds(layer, hb_2_intb([input_bounds])))
        if i == 1
            push!(bounds_i, bounds)
        end
        W_ip1 = net.layers[i+1].weights
        b_ip1 = net.layers[i+1].bias
        n_nodes_ip1 = size(W_ip1, 1)
        m = Model(Gurobi.Optimizer)
        set_silent(m)
        xvars = @variable(m, x[1:n_nodes_im1])
        add_var_bounds(m, xvars, input_bounds)
        zvars = @variable(m, z[1:n_nodes_i])
        ẑvars = []
        for j in 1:n_nodes_i
            push!(ẑvars, dot(W_i[j, :], xvars) + b_i[j])
            # link z and ẑ via relu
            δ = @variable(m, binary=true)
            @constraint(m, zvars[j] <= ẑvars[j] - low(bounds_i)[j]*(1 - δ))
            @constraint(m, zvars[j] <= high(bounds_i)[j]*δ)
            @constraint(m, zvars[j] >= 0)
            @constraint(m, zvars[j] >= ẑvars[j])
        end
        for k in 1:n_nodes_ip1
            obj = dot(W_ip1[k, :], zvars) + b_ip1[k]
            @objective(m, Max, obj)
            optimize!(m)
            ub = objective_value(m)
            @objective(m, Min, obj)
            optimize!(m)
            lb = objective_value(m)
            push!(lows, lb)
            push!(highs, ub)
        end
        bounds_ip1 = Hyperrectangle(low=lows, high=highs)
        push!(bounds, bounds_ip1)
    end
    return bounds
end

function tighten_bounds(net::NeuralVerification.Network, domain::Hyperrectangle, bounds)
    """ given a set of inputs to a layer, tighten the bounds on each neuron in the layer
    by considering activation patterns of other neurons in the layer
    """
    # note, bounds[1] is the domain / input to layer 1
    infos = []
    # intra-layer tightening
    for (i, layer) in enumerate(net.layers) 
        println("Tightening bounds for layer $i")
        input_bounds = bounds[i]
        if i > 1
            input_bounds = take_max(input_bounds) # turn pre-act into post act bounds
        end
        output_bounds = bounds[i+1]
        info = intra_layer_tighten(layer, input_bounds, output_bounds, i)
        push!(infos, info)
    end
    # inter-layer tightening? 
    ub_gaps = [infos[i][1] for i in 1:length(net.layers)]
    lb_gaps = [infos[i][2] for i in 1:length(net.layers)]
    stabs = [infos[i][3] for i in 1:length(net.layers)]
    ub_gap_fracs = [infos[i][4] for i in 1:length(net.layers)]
    lb_gap_fracs = [infos[i][5] for i in 1:length(net.layers)]
    return (ub_gaps, lb_gaps, stabs, ub_gap_fracs, lb_gap_fracs)
end

function tighten_bounds_between(net::NeuralVerification.Network, domain::Hyperrectangle, bounds)
    """ given a set of inputs (i-1) to a layer (i), tighten the bounds on each neuron in the next layer (i+1) by considering activation patterns of neurons in layer (i)
    """
    # b = init_bounds(net, domain)
    infos = []
    # inter-layer tightening
    for (i, layer_i) in enumerate(net.layers[1:end-1]) 
        println("Tightening bounds for layer $(i+1) using layer $i \n ----------------------------------------------------------------")
        input_bounds = bounds[i]
        if i > 1
            input_bounds = take_max(input_bounds) # turn pre-act into post act bounds
        end
        intermediate_bounds = bounds[i+1]
        layer_ip1 = net.layers[i+1]
        output_bounds = bounds[i+2]
        info = inter_layer_tighten(layer_i, layer_ip1, input_bounds, intermediate_bounds, output_bounds, i)
        push!(infos, info)
    end
    # 
    n = length(net.layers)-1
    ub_gaps = [infos[i][1] for i in 1:n]
    lb_gaps = [infos[i][2] for i in 1:n]
    stabs = [infos[i][3] for i in 1:n]
    ub_gap_fracs = [infos[i][4] for i in 1:n]
    lb_gap_fracs = [infos[i][5] for i in 1:n]
    return (ub_gaps, lb_gaps, stabs, ub_gap_fracs, lb_gap_fracs)
end

function unstable_neurons(bounds::Vector{<:Hyperrectangle})
    """ return indices of unstable neurons in a layer given bounds
    """
    unstable = []
    for b in bounds
        push!(unstable, unstable_neurons(b))
    end
    return unstable
end

function unstable_neurons(bounds::Hyperrectangle)
    return low(bounds) .< 0 .&& high(bounds) .> 0
end

function intra_layer_tighten(layer::NeuralVerification.Layer, input_bounds, output_bounds, i)
    """ tighten bounds on layer `i` considering activation patterns of other neurons in the same layer
    """
    n_nodes_i, n_nodes_im1 = size(layer.weights)
    unstable_out = unstable_neurons(output_bounds) 
    # only A has to be unstable to affect B
    perms = [p for p in permutations(1:n_nodes_i, 2) if unstable_out[p[1]]] # filter perms 
    println("perms: $perms")
    ub_gaps, lb_gaps, stab, ub_gap_fracs, lb_gap_fracs = [], [], 0, [], []
    for perm in perms
        println("For layer $i, considering permutation $perm")
        ub_gap_i, lb_gap_i, stab_i, ub_gf_i, lb_gf_i = solve_intra_layer_2(layer, input_bounds, output_bounds, i, perm)
        push!(ub_gaps, ub_gap_i)
        push!(lb_gaps, lb_gap_i)
        stab += stab_i
        push!(ub_gap_fracs, ub_gf_i)
        push!(lb_gap_fracs, lb_gf_i)
    end
    return (ub_gaps, lb_gaps, stab, ub_gap_fracs, lb_gap_fracs)
end

function inter_layer_tighten(layer_i::NeuralVerification.Layer, layer_ip1::NeuralVerification.Layer, input_bounds, intermediate_bounds, output_bounds, i)
    """ tighten bounds on layer `i+1` considering activation patterns of neurons in layer `i`
    """
    n_nodes_i, n_nodes_im1 = size(layer_i.weights)
    n_nodes_ip1 = size(layer_ip1.weights,1)
    unstable_i = unstable_neurons(intermediate_bounds) 
    # only A has to be unstable to affect B
    perms = [(z_i, z_ip1) for z_i in 1:n_nodes_i, z_ip1 in 1:n_nodes_ip1 if unstable_i[z_i]]
    # perms = [p for p in permutations(1:n_nodes_i, 2) if unstable_in[p[1]]] # filter perms 
    println("perms: $perms")
    ub_gaps, lb_gaps, stab, ub_gap_fracs, lb_gap_fracs = [], [], 0, [], []
    for perm in perms
        println("considering permutation $perm")
        ub_gap_i, lb_gap_i, stab_i, ub_gf_i, lb_gf_i = solve_inter_layer_2(layer_i, layer_ip1, input_bounds, intermediate_bounds, output_bounds, i, perm)
        push!(ub_gaps, ub_gap_i)
        push!(lb_gaps, lb_gap_i)
        stab += stab_i
        push!(ub_gap_fracs, ub_gf_i)
        push!(lb_gap_fracs, lb_gf_i)
    end
    return (ub_gaps, lb_gaps, stab, ub_gap_fracs, lb_gap_fracs)
end

function add_var_bounds(m, vars::Vector{VariableRef}, bounds::Hyperrectangle)
     for j in 1:length(vars)
        @assert(low(bounds)[j] <= high(bounds)[j])
        println("Adding bounds for var $j: [", low(bounds)[j], ",", high(bounds)[j], "]")
        @constraint(m, low(bounds)[j] <= vars[j] <= high(bounds)[j])
    end
end
function add_var_bounds(m, vars::Vector{VariableRef}, bounds::Vector{<:Vector})
    for j in 1:length(vars)
        @constraint(m, bounds[j][1] <= vars[j] <= bounds[j][2])
    end
end

function get_interval_bounds(W_row::Vector{Float64}, bias_i::Float64, input_bounds::Hyperrectangle)
    """ get interval bounds for a neuron given weights, bias, and input bounds
    """
    ints = [interval(low(input_bounds)[j], high(input_bounds)[j]) for j in 1:length(W_row)]
    return sum(W_row .* ints) + bias_i
end

function solve_intra_layer_2(layer::NeuralVerification.Layer, input_bounds, output_bounds, i, combo)
    """ solve for bounds on layer `i` considering activation patterns of 2 neurons in `combo`
    """
    # Consider 2 nodes: node A and node B 
    # nodeA is combo[1], nodeB is combo[2]
    # consider how A affects B 
    W = layer.weights
    bias = layer.bias
    n_nodes_i, n_nodes_im1 = size(W)
    # first bounds in array are actually domain (bounds_0)
    Aind = combo[1]
    Bind = combo[2]
    println("Original bounds for neuron A($Aind): [", low(output_bounds)[Aind], ",", high(output_bounds)[Aind])
    println("Original bounds for neuron B($Bind): [", low(output_bounds)[Bind], ",", high(output_bounds)[Bind])
    println("output_bounds: ", low(output_bounds), " ", high(output_bounds))
    println("w: ", W)
    # A -> B (how A affects B)
    function run_opt(on::Bool)
        m = Model(Gurobi.Optimizer)
        set_silent(m)
        # create variables for the nodes at layer i-1
        xvars = @variable(m, x[1:n_nodes_im1])
        add_var_bounds(m, xvars, input_bounds)
        nodeAexpr = dot(W[Aind, :], xvars) + bias[Aind]
        nodeBexpr = dot(W[Bind, :], xvars) + bias[Bind]
        # sanity check 
        @objective(m, Max, nodeBexpr)
        optimize!(m)
        UB_sanity = objective_value(m)
        @objective(m, Min, nodeBexpr)
        optimize!(m)
        LB_sanity = objective_value(m)
        println("Sanity check bounds for neuron B($Bind) before constraining A: [$LB_sanity, $UB_sanity]")
        @assert(LB_sanity >= low(output_bounds)[Bind] - 1e-6)
        @assert(UB_sanity <= high(output_bounds)[Bind] + 1e-6)
        ##################################################################################
        if on
            # check it's possible 
            @objective(m, Max, nodeAexpr)
            optimize!(m)
            val = objective_value(m)
            if val < 0
                println("Infeasible to set neuron A($Aind) on since max is $val")
                return low(output_bounds)[Bind], high(output_bounds)[Bind]
            end
            @constraint(m, nodeAexpr >= 0)
        else
            # check it's possible 
            @objective(m, Min, nodeAexpr)
            optimize!(m)
            val = objective_value(m)
            if val > 0
                println("Infeasible to set neuron A($Aind) off since min is $val")
                return low(output_bounds)[Bind], high(output_bounds)[Bind]
            end
            @constraint(m, nodeAexpr <= 0)
        end
        @objective(m, Max, nodeBexpr)
        optimize!(m)
        UB = objective_value(m)
        @objective(m, Min, nodeBexpr)
        optimize!(m)
        LB = objective_value(m)
        @assert(LB <= UB)
        @assert(LB >= LB_sanity)
        @assert(UB <= UB_sanity)
        return LB, UB
    end
    ###################################################
    # first UB and LB of B when A is off 
    LB_of_B_when_A_off, UB_of_B_when_A_off = run_opt(false)
    ##################################################
    # now solve for UB and LB of B when A is on  
    ###################################################
    LB_of_B_when_A_on, UB_of_B_when_A_on = run_opt(true)
    ####################################################
    println("Bounds for neuron B($Bind) when A($Aind) is off: [$LB_of_B_when_A_off, $UB_of_B_when_A_off]")
    println("Bounds for neuron B($Bind) when A($Aind) is on: [$LB_of_B_when_A_on, $UB_of_B_when_A_on]")
    blow = low(output_bounds)[Bind]
    bhi = high(output_bounds)[Bind]
    # bint = get_interval_bounds(W[Bind, :], bias[Bind], input_bounds)
    # bmin = min(blow, bint.lo)
    # bmax = max(bhi, bint.hi)
    # println("B bounds from int arithmetic are [$bmin, $bmax]")
    # @assert(bmin <= LB_of_B_when_A_off || bmin ≈ LB_of_B_when_A_off)
    # @assert(bmin <= LB_of_B_when_A_on || bmin ≈ LB_of_B_when_A_on)
    # @assert(bmax >= UB_of_B_when_A_off || bmax ≈ UB_of_B_when_A_off)
    # @assert(bmax >= UB_of_B_when_A_on || bmax ≈ UB_of_B_when_A_on)
    # calculate how much bound is tightened by 
    # we want to greatest LB and the smallest UB to calculate the gaps: (u - t^*_{UB}) and (t^*_{LB} - l)
    ub_gap = bhi - min(UB_of_B_when_A_off, UB_of_B_when_A_on)
    ub_gap = max(ub_gap, 0.0) # incase bounds we started with were tighter than naive LP solution
    ub_gap_frac = ub_gap / (bhi - blow)
    lb_gap = max(LB_of_B_when_A_off, LB_of_B_when_A_on) - blow
    lb_gap = max(lb_gap, 0.0)
    lb_gap_frac = lb_gap / (bhi - blow)
    # @assert(ub_gap >= 0)
    # @assert(lb_gap >= 0)
    println("UB gap: $ub_gap")
    println("LB gap: $lb_gap")
    # tally how many relus are stabilized ("stabilizing constraint" is added)
    stab = Int(LB_of_B_when_A_off*UB_of_B_when_A_off >= 0 && blow*bhi < 0 ) + Int(LB_of_B_when_A_on*UB_of_B_when_A_on >= 0 && blow*bhi < 0) # check if have same sign
    println("Number of stabilizing constraints by considering neuron A: $stab")

    return ub_gap, lb_gap, stab, ub_gap_frac, lb_gap_frac
end

function solve_inter_layer_2(layer_i::NeuralVerification.Layer, layer_ip1::NeuralVerification.Layer, input_bounds, intermediate_bounds, output_bounds, i, combo)
    """ solve for bounds on layer `i+1` considering activation patterns of 1 neurons in `combo` from layer `i`
    """
    # Consider 2 nodes: node A and node B 
    # nodeA is combo[1] from layer i, nodeB is combo[2] from layer i+1
    # consider how A affects B 
    W_i = layer_i.weights
    bias_i = layer_i.bias
    W_ip1 = layer_ip1.weights
    bias_ip1 = layer_ip1.bias
    n_nodes_i, n_nodes_im1 = size(W_i)
    n_nodes_ip1 = size(W_ip1, 1)
    @assert(n_nodes_i == size(W_ip1, 2))
    # first bounds in array are actually domain (bounds_0)
    Aind = combo[1]
    Bind = combo[2]
    # A -> B (how A affects B)
    function run_opt(on::Bool)
        m = Model(Gurobi.Optimizer)
        set_silent(m)
        # create variables for the nodes at layer i-1
        xvars = @variable(m, x[1:n_nodes_im1])
        add_var_bounds(m, xvars, input_bounds)
        # create variables for the nodes at layer i (post-activation)
        zvars = @variable(m, z[1:n_nodes_i])
        # link xvars to zvars via layer i
        ẑvars = []
        for j in 1:n_nodes_i
            push!(ẑvars, dot(W_i[j, :], xvars) + bias_i[j])
        end
        # link z and ẑ via relu
        for j in [1:Aind-1..., Aind+1:n_nodes_i...]
            δ = @variable(m, binary=true)
            @constraint(m, zvars[j] <= ẑvars[j] - low(intermediate_bounds)[j]*(1 - δ))
            @constraint(m, zvars[j] <= high(intermediate_bounds)[j]*δ)
            @constraint(m, zvars[j] >= 0)
            @constraint(m, zvars[j] >= ẑvars[j])
        end
        # now handle neuron A with fixed activation 
        if on
            println("ẑvars[Aind] >= 0: ", ẑvars[Aind])
            @constraint(m, ẑvars[Aind] >= 0)
            @constraint(m, zvars[Aind] == ẑvars[Aind])
            @constraint(m, high(intermediate_bounds)[Aind] >= ẑvars[Aind] >= low(intermediate_bounds)[Aind])
        else
            @constraint(m, ẑvars[Aind] <= 0)
            @constraint(m, zvars[Aind] == 0)
            @constraint(m, high(intermediate_bounds)[Aind] >= ẑvars[Aind] >= low(intermediate_bounds)[Aind])
        end
        nodeBexpr = dot(W_ip1[Bind, :], zvars) + bias_ip1[Bind]
        @objective(m, Max, nodeBexpr)
        optimize!(m)
        UB = objective_value(m)
        @objective(m, Min, nodeBexpr)
        optimize!(m)
        LB = objective_value(m)
        return LB, UB
    end
    ###################################################
    # first UB and LB of B when A is off 
    LB_of_B_when_A_off, UB_of_B_when_A_off = run_opt(false)
    ##################################################
    # now solve for UB and LB of B when A is on  
    ###################################################
    LB_of_B_when_A_on, UB_of_B_when_A_on = run_opt(true)
    ####################################################
    # println("Orginal bounds for neuron A: [", low(output_bounds)[Aind], ",", high(output_bounds)[Aind])
    println("Orginal bounds for neuron B: [", low(output_bounds)[Bind], ",", high(output_bounds)[Bind])
    println("Bounds for neuron B when A is off: [$LB_of_B_when_A_off, $UB_of_B_when_A_off]")
    println("Bounds for neuron B when A is on: [$LB_of_B_when_A_on, $UB_of_B_when_A_on]")
    blow = low(output_bounds)[Bind]
    bhi = high(output_bounds)[Bind]
    # bint = get_interval_bounds(W_ip1[Bind, :], bias_ip1[Bind], take_max(intermediate_bounds))
    # bmin = min(blow, bint.lo)
    # bmax = max(bhi, bint.hi)
    # println("B bounds from int arithmetic are [$bmin, $bmax]")
    # @assert(bmin <= LB_of_B_when_A_off || bmin ≈ LB_of_B_when_A_off)
    # @assert(bmin <= LB_of_B_when_A_on || bmin ≈ LB_of_B_when_A_on)
    # @assert(bmax >= UB_of_B_when_A_off || bmax ≈ UB_of_B_when_A_off)
    # @assert(bmax >= UB_of_B_when_A_on || bmax ≈ UB_of_B_when_A_on)
    # calculate how much bound is tightened by 
    # we want to greatest LB and the smallest UB to calculate the gaps: (u - t^*_{UB}) and (t^*_{LB} - l)
    ub_gap = bhi - min(UB_of_B_when_A_off, UB_of_B_when_A_on)
    ub_gap = max(ub_gap, 0.0) # incase bounds we started with were tighter than naive LP solution
    ub_gap_frac = ub_gap / (bhi - blow)
    lb_gap = max(LB_of_B_when_A_off, LB_of_B_when_A_on) - blow
    lb_gap = max(lb_gap, 0.0)
    lb_gap_frac = lb_gap / (bhi - blow)
    # @assert(ub_gap >= 0)
    # @assert(lb_gap >= 0)
    println("UB gap: $ub_gap")
    println("LB gap: $lb_gap")
    # tally how many relus are stabilized ("stabilizing constraint" is added)
    stab = Int(LB_of_B_when_A_off*UB_of_B_when_A_off >= 0 && blow*bhi < 0 ) + Int(LB_of_B_when_A_on*UB_of_B_when_A_on >= 0 && blow*bhi < 0) # check if have same sign
    println("Number of stabilizing constraints by considering neuron A: $stab")

    return ub_gap, lb_gap, stab, ub_gap_frac, lb_gap_frac
end

function acc_init()
    x_lead = [90,110]
    v_lead = [32, 32.2]
    gamma_lead = [0,0]
    x_ego = [10,11]
    v_ego = [30, 30.2]
    gamma_ego = [0, 0]
    var_list = [x_lead, v_lead, gamma_lead, x_ego, v_ego, gamma_ego]
    domain = Hyperrectangle(
        low=[v_range[1] for v_range in var_list], 
        high=[v_range[2] for v_range in var_list]
        )
    nnet_name = "acc_controller.nnet"
    return domain, nnet_name
end

function avoid_robot_init()
    domain = Hyperrectangle(low=[-4.0, 2.0], high=[6.1, 7.1])
    nnet_name = "avoid_robot_network_clamped.nnet"
    return domain, nnet_name
end

function nav_init()
    domain = Hyperrectangle(low=[-3.5, -3.5, -1., -2.], high=[3.5, 3.5, 3., 1.])
    nnet_name = "nn-nav-set.nnet"
    return domain, nnet_name
end

function run_tightening(example::String, bounds_type::String)
    """ run bound tightening for a given example and bounds type
    """
    if example == "acc"
        domain, nnet_name = acc_init()
    elseif example == "avoid_robot"
        domain, nnet_name = avoid_robot_init()
    elseif example == "nav"
        domain, nnet_name = nav_init()
    else
        error("Unknown example: $example")
    end
    net = read_nnet(nnet_name)

    if bounds_type == "interval"
        bounds = compute_interval_bounds(net, domain)
    elseif bounds_type == "ai2z"
        bounds = NeuralVerification.get_bounds(Ai2z(), net, domain; before_act = true)
    elseif bounds_type == "mip"
        bounds = compute_mip_bounds_2layer(net, domain)
    end
    # this calculates how much tighter bounds could be made by considering intra-layer constraints but does not actually tighten them
    type = "intra"
    output_intra = tighten_bounds(net, domain, bounds)
    plot_stuff(output_intra..., example, bounds_type, type)

    # this does the same thing but now considering inter-layer constraints ONLY
    type = "inter"
    output_inter = tighten_bounds_between(net, domain, bounds)
    plot_stuff(output_inter..., example, bounds_type, type)
end

function plot_stuff(ub_gaps, lb_gaps, stabs, ub_gap_fracs, lb_gap_fracs, nnet_name, bound_type, inter_or_intra)
    """ plot stuff from tightening results
    """
    figpre = ""*nnet_name*"_"*bound_type*"_"*inter_or_intra*"_"
    # plot stuff 
    pl1 = histogram(ub_gaps[1], bins=20, title="UB Gaps Layer 1", xlabel="UB Gap", ylabel="Count")
    pl2 = histogram(ub_gaps[2], bins=20, title="UB Gaps Layer 2", xlabel="UB Gap", ylabel="Count")
    pl3 = histogram(lb_gaps[1], bins=20, title="LB Gaps Layer 1", xlabel="LB Gap", ylabel="Count")
    pl4 = histogram(lb_gaps[2], bins=20, title="LB Gaps Layer 2", xlabel="LB Gap", ylabel="Count")
    pl5 = plot(pl1, pl3, pl2, pl4, layout=(2,2));
    savefig(pl5, figpre*"bound_gaps_histograms.png")

    println("Total number of stabilizing constraints added: ", stabs)

    pl1 = histogram(ub_gap_fracs[1], bins=20, title="UB Gap Fracs Layer 1", xlabel="UB Gap Fraction", ylabel="Count")
    pl2 = histogram(ub_gap_fracs[2], bins=20, title="UB Gap Fracs Layer 2", xlabel="UB Gap Frac", ylabel="Count")
    pl3 = histogram(lb_gap_fracs[1], bins=20, title="LB Gap Fracs Layer 1", xlabel="LB Gap Fraction", ylabel="Count")
    pl4 = histogram(lb_gap_fracs[2], bins=20, title="LB Gap Fracs Layer 2", xlabel="LB Gap Frac", ylabel="Count")
    pl5 = plot(pl1, pl3, pl2, pl4, layout=(2,2));
    display(pl5)
    savefig(pl5, figpre*"bound_gap_fracs_histograms.png")
end

run_tightening("avoid_robot", "interval")


