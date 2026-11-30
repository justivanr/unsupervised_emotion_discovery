import os
import re
import sys
import random
import numpy as np
from umap import UMAP
from tqdm import tqdm
from pathlib import Path
from scdeed import scDEED
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.cluster import AgglomerativeClustering, SpectralClustering, KMeans

sys.path.append(str(Path(__file__).parent))


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)


def calculate_combined_score(ari_mean, ari_std, silhouette_mean, silhouette_std):
    """
    Computes a complex combined score based on ARI and Silhouette,
    weighted according to the standard deviation and with nonlinear
    penalties for low scores.

    Parameters:
    - ari_mean: Mean ARI for a given value of k
    - ari_std: Standard deviation of the ARI for a given value of k
    - silhouette_mean: Mean Silhouette score for a given value of k
    - silhouette_std: Standard deviation of the Silhouette score for a given value of k
    """

    # Normalize ARI and Silhouette scores to the range [0, 1]
    ari_normalized = ari_mean / (ari_mean + 1)
    silhouette_normalized = silhouette_mean / (silhouette_mean + 1)

    # Dynamic weighting based on stability (standard deviation)
    ari_weight = 1 / (1 + np.exp(ari_std))  # Higher deviation -> lower weight
    silhouette_weight = 1 / (1 + np.exp(silhouette_std))

    # Nonlinear penalties if ARI or Silhouette fall below a threshold
    penalty_factor_ari = 1 if ari_mean >= 0.7 else np.exp(-(0.7 - ari_mean) * 10)
    penalty_factor_silhouette = 1 if silhouette_mean >= 0.7 else np.exp(-(0.7 - silhouette_mean) * 10)

    # Compute weighted and penalized scores
    ari_adjusted = ari_normalized * ari_weight * penalty_factor_ari
    silhouette_adjusted = silhouette_normalized * silhouette_weight * penalty_factor_silhouette

    # Use a nonlinear function to combine the two scores
    combined_score = np.sqrt(ari_adjusted ** 2 + silhouette_adjusted ** 2)
    return combined_score


def apply_clustering(X, k, random_state=42):
    results = {}

    # KMeans
    kmeans = KMeans(n_clusters=k, random_state=random_state)
    kmeans_labels = kmeans.fit_predict(X)
    results['KMeans'] = kmeans_labels
    
    # Agglomerative Clustering
    agglo = AgglomerativeClustering(n_clusters=k)
    agglo_labels = agglo.fit_predict(X)
    results['Agglomerative'] = agglo_labels

    # Spectral Clustering
    spectral = SpectralClustering(n_clusters=k, affinity='nearest_neighbors', random_state=random_state)
    spectral_labels = spectral.fit_predict(X)
    results['Spectral'] = spectral_labels
    return results


def calculate_ari_consensus(clusterings):
    '''
    The calculate_ari_consensus function takes the clustering results
    produced by different algorithms and computes the ARI for every pair
    of algorithms.

    This allows you to evaluate how similar the partitions produced by
    different methods are.
    '''
    algorithms = list(clusterings.keys())
    ari_scores = []

    for i in range(len(algorithms)):
        for j in range(i + 1, len(algorithms)):
            labels1 = clusterings[algorithms[i]]
            labels2 = clusterings[algorithms[j]]
            ari = adjusted_rand_score(labels1, labels2)
            ari_scores.append((algorithms[i], algorithms[j], ari))
    return ari_scores


def optimizer(X, n_neighbors=[5, 15, 30, 40, 50], min_dist=[0.0, 0.1, 0.0001, 0.01], k_min=15, k_max=60, random_state=42):

    np.random.seed(random_state)
    num_rows = X.shape[0]

    # Define the range of k based on the n.o of rows. If the number of rows is between k_min and k_max
    # => create about 5 evenly spaced values. Start from 15 up to a value slightly smaller than the n.o rows.
    if num_rows > k_min and num_rows < k_max:
        k_range = np.linspace(15, num_rows - 1, min(5, num_rows - 15 + 1), dtype=int)

    # If the dataset is very small (fewer than k_min rows)
    # => create a sequence from 1 up to almost the total n.o of rows
    elif num_rows < k_min:
        k_range = np.arange(1, num_rows - 1)

    # If dataset is large (greater than or equal to k_max)
    # => create a sequence starting from k_min up to almost k_max, increasing in steps of 5
    else:
        k_range = np.arange(k_min, k_max - 1, 5)

    print("The k range is:", k_range)

    best_overall_score = -np.inf
    best_overall_k = None
    best_overall_clustering = None
    silhouette_scores = {}
    ari_combinations = []

    k_values = []
    ari_ratios = []
    silhouette_ratios = []
    combined_scores = []

    # scDEED: find best UMAP parameters and compute n.o dubious
    # and trustworthy cells for each parameter combination
    param_list = scDEED(X, K=3, n_neighbors=n_neighbors, min_dist=min_dist)
    best_umap_params = None
    fewest_dubious_cells = np.inf

    for umap_params, cell_data in param_list:
        dubious_cells_count = len(cell_data['dubious_cells'])
        if dubious_cells_count < fewest_dubious_cells or (dubious_cells_count == fewest_dubious_cells):
            fewest_dubious_cells = dubious_cells_count
            best_umap_params = umap_params

    if best_umap_params:
        umap = UMAP(n_neighbors=best_umap_params['n_neighbors'],min_dist=best_umap_params['min_dist'], n_components=5,random_state=42, metric='cosine',  n_jobs=1 )
        umap_embedding = umap.fit_transform(X)

        for k in tqdm(k_range):
            clusterings = apply_clustering(umap_embedding, k, random_state=random_state)
            consensus_ari = calculate_ari_consensus(clusterings)

            for alg1, alg2, ari in consensus_ari:
                ari_combinations.append((k, alg1, alg2, ari))

            silhouette_scores[k] = {
                'KMeans': silhouette_score(umap_embedding, clusterings['KMeans']),
                'Agglomerative': silhouette_score(umap_embedding, clusterings['Agglomerative']),
                'Spectral': silhouette_score(umap_embedding, clusterings['Spectral']),
            }

            ari_mean = np.mean([ari for _, _, ari in consensus_ari])
            ari_std = np.std([ari for _, _, ari in consensus_ari])
            silhouette_mean = np.mean(list(silhouette_scores[k].values()))
            silhouette_std = np.std(list(silhouette_scores[k].values()))
            ari_ratio = ari_mean * (1 + np.exp(-ari_std)) * np.log(3)
            silhouette_ratio = silhouette_mean * (1 + np.exp(-silhouette_std)) * np.log(3)
            combined_score = calculate_combined_score(ari_mean, ari_std, silhouette_mean, silhouette_std)

            k_values.append(k)
            ari_ratios.append(ari_ratio)
            silhouette_ratios.append(silhouette_ratio)
            combined_scores.append(combined_score)

            if combined_score > best_overall_score:
                best_overall_score = combined_score
                best_overall_k = k
                best_overall_clustering = clusterings

    return {
        'best_k': best_overall_k,
        'best_clustering': best_overall_clustering,
        'silhouette_scores': silhouette_scores,
        'ari_combinations': ari_combinations,
        'umap_embedding': umap_embedding,
        'best_umap_params': best_umap_params,
        'k_values': k_values,
        'ari_ratios': ari_ratios,
        'silhouette_ratios': silhouette_ratios,
        'combined_scores': combined_scores
    }
