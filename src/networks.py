# loads empirical network & builds synthetic food web graphs and loads them. Erdos Renyi and PNM.

import networkx as nx
import numpy as np

def load_little_rock_lake(filepath="maayan-foodweb/out.maayan-foodweb"):
    # loads the little rock lake food web and returns directed graph prey-> predator
    G = nx.DiGraph()
    with open(filepath, "r") as f: #r for read mode
        for line in f:
            line = line.strip() #strips trailing and ending line space
            if not line or line.startswith("%") or line.startswith("#"): #skips empty lines or lines w/ leading %
                continue
            prey, predator = map(int, line.split()[:2])
            if prey == 1 or predator == 1:
                continue
            G.add_edge(prey, predator)
    return G

def generate_ER(S,C,rng=None):
    # Funciton generates a Erdos-Renyi random graph
    #
    #
    #
    #
    if rng is None:
        rng = np.random.default_rng()

    adj = rng.random((S, S)) < C #creates adj matrix for all pairs of nodes. If rand # is < C then edge exists(1)
    G = nx.from_numpy_array(adj, create_using=nx.DiGraph) # looks at all 1s and 0s in adj matrix and converst to digraph

    return G



def generate_PNM(S, C, alpha = 1.0, gamma = 2.0, rng=None):
    # This function generates a synthetic food web using the probabilistic niche model
    #
    # input  : S, Species richness (# of nodes)
    #        : C, target connectance (L/S^2)
    #        : alpha, variable to control peak prob of pred eating prey when given prey is ideal size.
    #        : gamma, variable to control likelihood of eating prey outside of range. steepness at cutoff
    #        : rng, random number generator for producing distinct graphs
    # output : G, a synthetic directed (prey->pred) graph generated through the PNM 

    if rng is None:
        rng = np.random.default_rng()

    G = nx.DiGraph() #create directed graph
    G.add_nodes_from(range(S)) #add all nodes/species [0 - (n-1)]

    n = rng.uniform(0, 1, size=S) #randomly picks niche values for each species
    beta = (1 / (2 * C)) - 1 # calculate beta to calibrate synthethic graph to empirical connectance
    r = rng.beta(1, beta, size=S) * n #draw random number
    r[np.argmin(n)] = 0.0  # guarantee the smallest species is basal
    c = rng.uniform(r / 2, np.minimum(n, 1 - r / 2)) #choose ideal prey size without going out of bounds
    for pred in range(S):
        if r[pred] == 0:
            continue
        for prey in range(S):

            prob = alpha * (np.exp(- (np.abs( (n[prey]-c[pred])/(r[pred]/2) )**gamma)))#pnm formula
            if rng.random() < prob:
                G.add_edge(prey,pred) #uniform draw (Bernoulli), adds prey->pred edge if rand # < prob

    return G

def generate_valid_pnm(S, C, rng, alpha=1.0, gamma=2.0, tol=0.10, max_attempts=500):
    #This function makes sure that the pnm graph that was generated is valid and usable
    #usable means its weakly connected, >=1 basal species, and close to target connectance C
    for _ in range(max_attempts):
        G = generate_PNM(S=S, C=C, alpha=alpha, gamma=gamma, rng=rng)
        C_actual = G.number_of_edges() / (S ** 2)
        if nx.is_weakly_connected(G) and abs(C_actual - C) / C <= tol:
            return G
    raise RuntimeError("Could not generate a valid PNM within max_attempts.")

    


