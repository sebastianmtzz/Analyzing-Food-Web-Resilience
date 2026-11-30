###
# File for all removal methods and testing robustness
# Random, out degree (most relied upon nodes/most predators), food-web page rank, trophic level.

import networkx as nx #scipy pulled in by nx automatically
import numpy as np


STRATEGIES = ["out_degree", "pagerank", "trophic_top_down", "trophic_bottom_up", "random"]

def get_basal_species(G):
    return {
        node for node in G.nodes()
        if len([p for p in G.predecessors(node) if p != node]) == 0 #no self-loops, no prey for base species
    }

def get_original_prey_counts(G):
    # compute initial prey counts for nodes to calculate percent of removed food sources 
    # and leverage extinction threshold
    # input: G, the initial, untouched food web
    # output: initial_prey, a dictionary containing the initial # of all prey that each species had before any removals
    return {

        node : len([p for p in G.predecessors(node) if p != node])
        for node in G.nodes()

    }
        
        

def trigger_secondary_extinctions(G, basal_nodes, initial_prey, extinction_threshold):
    # this function removes species that have no prey left as an effect of removing a primary species removal
    # removing all species that's gonna die off once a species is removed.
    # input  : G, the empirical Little Rock Lake food web
    #        : basal_nodes, a set of all basal nodes in the network
    #        : initial_prey, a dictionary with structure node : initial prey count, for calculating fraction
    #        : extinction_threshold, a float containing the % of prey required for a species to go extinct
    # output : secondary_lost, the # of secondary species that went extinct 

    secondary_lost = 0
    while True:
        starved = [
            node for node in G.nodes()
            if node not in basal_nodes
            and (initial_prey[node] - len([p for p in G.predecessors(node) if p != node])) / initial_prey[node] >= extinction_threshold          
            
        ]
        if not starved:
            break
        G.remove_nodes_from(starved)
        secondary_lost += len(starved)
    return secondary_lost

def compute_trophic_levels(G, basal_nodes):
    # metadata for species trophic level, what's its distance from basal species.
    tl = {b: 1.0 for b in basal_nodes if b in G} # assigns trophic level 1.0 for autotrophs
    # the for loop below calculates the mean distance of a species from all basal species
    for node in G.nodes():
        if node in tl:
            continue
        paths = [
            nx.shortest_path_length(G, b, node)
            for b in basal_nodes if b in G and nx.has_path(G, b, node)
        ]
        tl[node] = 1.0 + (np.mean(paths) if paths else 0.0)
    return tl

def pick_target(G, method, basal_nodes):
    # picks the next species to remove based on method (out-degree, page rank, trophic level)
    if method == "random":
        return np.random.choice(list(G.nodes()))
    if method == "out_degree":
        scores = dict(G.out_degree())
    elif method == "pagerank":
        scores = nx.pagerank(G.reverse(copy = False), alpha=0.85)
    elif method == "trophic_top_down":
        scores = compute_trophic_levels(G, basal_nodes)
    elif method == "trophic_bottom_up":
        tl = compute_trophic_levels(G, basal_nodes)
        return min(tl, key=tl.get)
    return max(scores, key=scores.get)

def evaluate_web(G, extinction_threshold, n_random=100):
    #function saves the raw curves for each method of removal 
    #e.g if the method were "random" then it runs n_random times and stores n_random (x,y) pairs in results["random"]["curves"]
    results = {m: {"curves": [], "r50": []} for m in STRATEGIES}

    for m in STRATEGIES:
        runs = n_random if m == "random" else 1
        for _ in range(runs):
            x, y, r50 = run_removal(G, extinction_threshold, method=m)
            results[m]["curves"].append((x, y))
            results[m]["r50"].append(r50)

    return results

def evaluate_ensemble(webs, extinction_threshold, n_random_per_web=10):
    #
    # For each of the 50 synthetic webs, this function collects 1 curve for each method besides random(500) and puts
    # them into 1 list per strategy
    #
    combined = {m: {"curves": [], "r50": []} for m in STRATEGIES}

    for G in webs:
        single = evaluate_web(G, extinction_threshold, n_random=n_random_per_web)
        for m in STRATEGIES:
            combined[m]["curves"].extend(single[m]["curves"])
            combined[m]["r50"].extend(single[m]["r50"])

    return combined


def run_removal(G_orig, extinction_threshold, method="out_degree"):
    # simulates sequential species removal and tracks primary vs. secondary extinctions until the web collapses
    G = G_orig.copy()
    S = G.number_of_nodes()
    basal_nodes = get_basal_species(G)
    initial_prey = get_original_prey_counts(G) #initial # of prey for threshold


    primary = 0
    secondary = 0
    x_vals, y_vals = [0.0], [0.0] #hold fraction of primary removed, and secondary removed, respectively 
    r50 = None

    while G.number_of_nodes() > 0:
        target = pick_target(G, method, basal_nodes)
        G.remove_node(target)
        primary += 1
        secondary += trigger_secondary_extinctions(G, basal_nodes, initial_prey, extinction_threshold)

        if r50 is None and (primary + secondary) / S >= 0.50:
            r50 = primary / S

        x_vals.append(primary / S)
        y_vals.append(secondary / S)

    return x_vals, y_vals, r50