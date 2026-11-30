# file will be used for producing figure to display results. mainly based on robustness score (R_50)

import json # lets file read saved results from a json file
from pathlib import Path # confirms that results folder exists before saving to it
import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
from src.cascades import get_basal_species, compute_trophic_levels, run_removal

def draw_foodweb(G, z, title):
    """Draws G arranged vertically by trophic level so food-web layers are visible."""
    colors = ['#d61111', '#11c6d6', '#d67711', '#11d646', '#1b11d6', '#d611cc']
    node_colors = [colors[int(z[i])] for i in G.nodes()]

    # Compute trophic level for vertical (y) placement and spread nodes horizontally (x)
    basal = get_basal_species(G)
    tl = compute_trophic_levels(G, basal)
    pos = {}
    for idx, node in enumerate(sorted(G.nodes(), key=lambda n: tl[n])):
        # Small jitter on x so nodes at the same trophic level don't stack on top of each other
        pos[node] = (idx % 25 + np.random.uniform(-0.3, 0.3), tl[node])

    plt.figure(figsize=(8, 5))
    nx.draw_networkx_edges(G, pos, alpha=0.12, width=0.6, arrows=False)
    nx.draw_networkx_nodes(G, pos, node_size=60, node_color=node_colors)
    plt.ylabel("Trophic Level")
    plt.xticks([])
    plt.gca().spines["top"].set_visible(False)
    plt.gca().spines["right"].set_visible(False)
    plt.gca().spines["bottom"].set_visible(False)
    plt.tight_layout()
    plt.title(title)
    plt.show()

def build_trophic_partition(G):
    # builds a partition of the nodes in G based on their trophic level (basal, intermediate, top predator)
    basal = get_basal_species(G)
    z = {}
    for node in G.nodes():
        if node in basal:
            z[node] = 0  # red (plants / basal species)
        elif len([s for s in G.successors(node) if s != node]) == 0:
            z[node] = 2  # orange (top predators)
        else:
            z[node] = 1  # cyan (intermediate consumers)
    return z

def average_curves(curves):
    if len(curves) == 1:
        x, y = curves[0]
        return np.array(x), np.array(y), np.zeros_like(y)

    avg_final_x = np.mean([x[-1] for x, _ in curves])
    x_grid = np.linspace(0, avg_final_x, 101)
    interp_y = [np.interp(x_grid, x, y) for x, y in curves]
    return x_grid, np.mean(interp_y, axis=0), np.std(interp_y, axis=0)


def plot_extinction_curves(results, title="Food Web Robustness"):
    style = [
        ("Most Eaten First (Out-Degree)", "out_degree", "#d61111", "-"),
        ("PageRank", "pagerank", "#11c6d6", "-"),
        ("Top-Down (Apex Predators First)", "trophic_top_down", "#d67711", "-"),
        ("Bottom-Up (Basal Species First)", "trophic_bottom_up", "#11d646", "-"),
        ("Random Baseline", "random", "k", "--"),
    ]

    plt.figure(figsize=(7, 5))

    for name, method, color, ls in style:
        x, y_mean, y_sd = average_curves(results[method]["curves"])
        r50_mean = np.mean(results[method]["r50"])
        r50_sd = np.std(results[method]["r50"])

        label = f"{name} (R50 = {r50_mean:.2f} ± {r50_sd:.2f})" if len(results[method]["r50"]) > 1 else f"{name} (R50 = {r50_mean:.2f})"
        plt.plot(x, y_mean, color=color, linestyle=ls, linewidth=2, label=label)

    plt.plot([0, 1], [1, 0], color="gray", linestyle=":", linewidth=1)
    plt.xlabel("Fraction of Species Manually Removed")
    plt.ylabel("Fraction of Secondary Extinctions")
    plt.title(title)
    plt.xlim(0, 1.02)
    plt.ylim(-0.02, 1.02)
    plt.legend(frameon=False, fontsize=8.5)
    plt.tight_layout()
    plt.show()