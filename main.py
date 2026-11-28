# driver for all files
import json
from pathlib import Path
import numpy as np

import networks
import cascades
import plots

# Empirical Food Web + Data
G = networks.load_little_rock_lake()
S = G.number_of_nodes() # species richness/node count
L = G.number_of_edges() # count of edges
C = L/(S**2) #connectance = number of edges/# of all possible edges

rng = np.random.default_rng(seed=42)
G_pnm = networks.generate_PNM(S,C,rng)

# draw the food web colored by trophic role
z = plots.build_trophic_partition(G)
plots.draw_foodweb(G,z)

# plot the secondary extinction curves and R50 scores
plots.plot_extinction_curves(G, n_random=100)