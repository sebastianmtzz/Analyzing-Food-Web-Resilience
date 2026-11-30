# driver for all files
import json
from pathlib import Path
import numpy as np

import src.networks as networks
import src.cascades as cascades
import src.plots as plots




if __name__ == "__main__":
    
    # Empirical Food Web + Data
    G = networks.load_little_rock_lake()
    S = G.number_of_nodes() # species richness/node count
    L = G.number_of_edges() # count of edges
    C = L/(S**2) #connectance = number of edges/# of all possible edges


    # Synthetic Food Webs
    rng = np.random.default_rng(seed=42)

    print("Running ER ensemble...")
    Gs_er = [networks.generate_ER(S, C, rng) for _ in range(50)]
    er_results = cascades.evaluate_ensemble(Gs_er, extinction_threshold=0.8)

    print("Running PNM ensemble...")
    Gs_pnm = [networks.generate_valid_pnm(S=S, C=C, rng=rng) for _ in range(50)]
    pnm_results = cascades.evaluate_ensemble(Gs_pnm, extinction_threshold=0.8)

    print("Running empirical web...")
    emp_results = cascades.evaluate_web(G, extinction_threshold=0.8)


    # draw the food web colored by trophic role
   
    
    
    results_dir = Path("results")#creates path object pointing to results folder
    results_dir.mkdir(exist_ok=True)#creates that folder if it doesnt exist yet
    
    data = {

        "empirical" : emp_results,
        "pnm" : pnm_results,
        "er" : er_results,

    }

    with open(results_dir / "results_thresh_0.8.json","w") as f:#opens the file. w means write mode
        #f is the temporary file name so i can write to it
        json.dump(data, f, default=float)
    print("Results saved to results/results_thresh_0.8.json succesfully")

    
    # c. Pick a synthetic graph to draw as an example graph and get trophic partition (z)
    er_z = plots.build_trophic_partition(Gs_er[0]) # build_trophic_partition -> get_basal_species
    pnm_z = plots.build_trophic_partition(Gs_pnm[0])
    z = plots.build_trophic_partition(G)

    # d. Draw the graph
    plots.draw_foodweb(Gs_er[0],er_z,"Erdos Renyi Food Web")
    # e. plot the extinction curves (this function has been scaled to work for an array of graphs and one graph)
    plots.plot_extinction_curves(er_results,title="ER, n=50 (Threshold = 0.8)")


    # 2. Probabilisitc Niche Model
    
    # c. Pick a synthetic graph to draw as an example graph and get trophic partition (z)
    
    # d. Draw the graph
    plots.draw_foodweb(Gs_pnm[0], pnm_z,"Probabilistic Niche Model Food Web")
    # e. plot the extinction curves 
    plots.plot_extinction_curves(pnm_results,title="PNM, n=50 (Threshold = 0.8)")





    # Empirical Food Web
    # draw the food web colored by trophic role
    plots.draw_foodweb(G,z,"Empirical Food Web")
    plots.plot_extinction_curves(emp_results,"Little Rock Lake (Threshold = 0.8)")

    plots.plot_r50_comparison(emp_results, pnm_results, er_results, title="Robustness Comparison by Strategy (Threshold = 0.8)")



    

   
    