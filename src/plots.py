# file will be used for producing figure to display results. mainly based on robustness score (R_50)

import json # lets file read saved results from a json file
from pathlib import Path # confirms that results folder exists before saving to it
import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
import src.networks as networks
from matplotlib.patches import Patch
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

def plot_r50_comparison(emp_results, pnm_results, er_results, title):
    #function to plot r_50 values for each removal method for each graph
    strategies = [
        "out_degree",
        "pagerank",
        "trophic_top_down",
        "trophic_bottom_up",
        "random",
    ]
    labels = [
        "Out-Degree\n(Most Eaten)",
        "PageRank",
        "Top-Down\n(Apex First)",
        "Bottom-Up\n(Basal First)",
        "Random\nBaseline",
    ]

    # 1. Center anchors for the 5 strategies: [0, 1, 2, 3, 4]
    x = np.arange(len(strategies))
    offset = 0.18
    width = 0.30

    # 2. Extract a list of 5 R50 lists for each synthetic model. New list carries one list for each removal strategy.
    pnm_data = [pnm_results[m]["r50"] for m in strategies]
    er_data = [er_results[m]["r50"] for m in strategies]
    # np.mean handles both single targeted values and the 100 random runs(val/1 for any but random)
    emp_vals = [np.mean(emp_results[m]["r50"]) for m in strategies]

    fig, ax = plt.subplots(figsize=(9, 5))

    # 3 & 4. Draw PNM on the left and ER on the right of each center anchor
    ax.boxplot(
        pnm_data,
        positions=x - offset,
        widths=width,
        patch_artist=True,
        boxprops=dict(facecolor="#4C72B0", alpha=0.75),
        medianprops=dict(color="black", linewidth=1.5),
        flierprops=dict(marker="o", markersize=4, alpha=0.5),
    )

    ax.boxplot(
        er_data,
        positions=x + offset,
        widths=width,
        patch_artist=True,
        boxprops=dict(facecolor="#DD8452", alpha=0.75),
        medianprops=dict(color="black", linewidth=1.5),
        flierprops=dict(marker="o", markersize=4, alpha=0.5),
    )

    # 5. Overlay Little Rock Lake as diamonds right at the center anchors
    emp_handle = ax.scatter(
        x,
        emp_vals,
        color="#D62728",
        edgecolor="black",
        marker="D",
        s=65,
        zorder=5,
        label="Little Rock Lake",
    )

    # 6. Center x-axis labels and build custom legend handles for the box groups
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Robustness ($R_{50}$)")
    ax.set_title(title)
    ax.set_ylim(0, 0.55)  # R50 maxes out at 0.50; extra 0.05 keeps top markers unclipped
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    handles = [
        Patch(facecolor="#4C72B0", edgecolor="black", alpha=0.75, label="PNM (n=50)"),
        Patch(facecolor="#DD8452", edgecolor="black", alpha=0.75, label="ER (n=50)"),
        emp_handle,
    ]
    ax.legend(handles=handles, frameon=False)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    with open("results/results_thresh_0.8.json","r") as f:
        saved = json.load(f)

    emp = saved["empirical"]
    er = saved["er"]
    pnm = saved["pnm"]

    G = networks.load_little_rock_lake()
    S = G.number_of_nodes()
    C = G.number_of_edges() / (S ** 2)
    rng = np.random.default_rng(seed=42)

    G_er = networks.generate_ER(S, C, rng)
    G_pnm = networks.generate_valid_pnm(S=S, C=C, rng=rng)

    draw_foodweb(G, build_trophic_partition(G), "Empirical Food Web")
    draw_foodweb(G_er, build_trophic_partition(G_er), "Erdos Renyi Food Web")
    draw_foodweb(G_pnm, build_trophic_partition(G_pnm), "Probabilistic Niche Model Food Web")

    #extinction curve plots
    plot_extinction_curves(emp, title="Little Rock Lake (Threshold = 0.8)")
    plot_extinction_curves(pnm, title="PNM, n=50 (Threshold = 0.8)")
    plot_extinction_curves(er, title="ER, n=50 (Threshold = 0.8)")

    #side by side boxplots
    plot_r50_comparison(emp, pnm, er, title="Robustness Comparison by Strategy (Threshold = 0.8)")
