# driver for all files
import json
from pathlib import Path
import numpy as np

import src.networks as networks
import src.cascades as cascades
import src.plots as plots

# Empirical Food Web + Data
G = networks.load_little_rock_lake()
S = G.number_of_nodes() # species richness/node count
L = G.number_of_edges() # count of edges
C = L/(S**2) #connectance = number of edges/# of all possible edges
initial_prey = cascades.get_original_prey_counts(G) #initial # of prey for threshold


# Synthetic Food Webs
rng = np.random.default_rng(seed=42)
G_pnm = networks.generate_PNM(S=S,C=C,rng=rng)
G_er = networks.generate_ER(S,C,rng)


# draw the food web colored by trophic role
z = plots.build_trophic_partition(G)
plots.draw_foodweb(G,z)


if __name__ == "__main__":
    # plot the secondary extinction curves and R50 scores
    plots.plot_extinction_curves(G, n_random=100, initial_prey=initial_prey, extinction_threshold= 0.8)