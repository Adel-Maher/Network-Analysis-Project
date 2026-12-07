# Social Networks Final Project

## Project Overview
This repository contains the code, analysis, and final report for the **Introduction to Social Networks Final Project**. The primary goal of this project is to apply Social Network Analysis (SNA) to a real-world dataset and utilize Machine Learning (ML) to measure how much network structure helps explain relationships. 

The core of the project revolves around a **"Before vs. After SNA"** comparison, demonstrating how adding network-derived features impacts ML model performance.

---

## Project Objectives

### Part A: Network Analysis (SNA)
Exploration and quantification of the social structure using network metrics.
* **Graph Representation:** Matrix, edge lists, and adjacency lists.
* **Basic Metrics:** Node degree, average degree, connectivity, and special graph properties.
* **Advanced Metrics:** Centrality measures (Degree, Betweenness, Closeness, PageRank) and Clustering Coefficients.
* **Community Detection:** Identifying communities using modularity-based algorithms.

### Part B: Machine Learning (Before vs. After SNA)
Evaluating the predictive power of network features.
* **Problem Definition:** **Node Classification (Binary)** ΓÇö Predict whether a Twitch streamer uses explicit language (`mature` label) from node attributes (games played/liked, location, streaming habits) and network-derived features from the mutual-friendship graph.
* **Feature Engineering:**
  * **Before SNA:** Non-network features (node attributes, raw counts) or simple baselines.
  * **After SNA:** Baseline features + Network features (centrality, community IDs, common neighbors, Jaccard similarity, Adamic-Adar, preferential attachment).
* **Modeling:** Comparing at least two ML models (e.g., Logistic Regression vs. Random Forest) and justifying the final choice.
* **Evaluation:** Ensuring a fair comparison using identical train/test splits (with data leakage prevention for link prediction) and evaluating via Accuracy, Precision, Recall, F1, and ROC-AUC.

---

##  Dataset
* **Source:** ENGB Twitch Social Network subset
* **Dataset Name:** `ENGB Twitch Network`
* **Description:** 
  * **Nodes:** `7,126 users`
  * **Edges:** `35,324 mutual friendships`

---

## Tools & Technologies
* **Part A (SNA):** `R` (`igraph`) **no Python for Part A**
* **Part B (ML):** `Python` (`scikit-learn`, `NetworkX`), R (`caret`, `randomForest`) also acceptable
* **Data Manipulation:** `pandas`/`numpy` (Python) or base `R` / `tidyverse`
* **Visualization:** R plotting libraries (Part A) or `matplotlib`/`seaborn` (Part B)

---

## Repository Structure

```text
├── data/                   # Raw and processed dataset files
├── notebooks/              # Jupyter notebooks for Part A and Part B
│   ├── PartA_SNA.R         # Network analysis and visualization
│   └── PartB_ML.ipynb      # Machine learning before/after SNA
├── src/                    # Modular Python/R scripts (if applicable)
├── images/                 # Generated plots, graphs, and screenshots
├── reports/                # Final PDF report and supplementary docs
│   └── Project Report_twitch.pdf
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```
---

## Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Youssef-amr-TheSoloDev/Network-Analysis-Project.git
   cd Network-Analysis-Project
   ```

2. **Install dependencies:**
   If using Python, install the required packages:
   ```bash
   pip install -r requirements.txt
   ```


---

## Results & Insights

### Part A: Network Structure
#### **Visualizations:**
  ![Network Overview](/images/ENGB_network_overview.png)
* **Key Findings:** The network exhibits small-world properties. All 7,126 users are part of one connected component. The average degree is approximately 9.9 friends, with degrees ranging from 1 to 720. The network is undirected, unweighted, and not bipartite, meaning it cannot be divided into two groups where friendships only run between the groups.

### Part B: Machine Learning Performance
**Model Chosen:** Logistic Regression *(Justification: Selected via 5-fold CV on positive-class F1, 0.6482 ± 0.0124 on Before-SNA training features.)*

| Feature Set | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Before SNA** (Logistic Regression) | 0.5968 | — | — | 0.6457 | 0.6325 |
| **Before SNA** (Random Forest) | 0.5996 | — | — | 0.6328 | 0.6473 |
| **After SNA** (Logistic Regression) | **0.6038** | — | — | **0.6493** | 0.6379 |
| **After SNA** (Random Forest) | **0.6066** | — | — | 0.6316 | **0.6489** |

> Precision and Recall are recorded in `data/twitch/ENGB/processed/section8_outputs/` (not shown in the summary table). Paired McNemar tests found no significant Before/After difference (p = 0.363 for LR, p = 0.563 for RF; 95% CI on accuracy ±2.5 points).

**Key Insights:**
* **Performance Jump:** Adding SNA features improved the F1-score by 8%, demonstrating the value of network structure.
* **Feature Importance:** The most predictive network features were Common Neighbors, PageRank, and Jaccard similarity, suggesting that relationships in this network are primarily driven by triadic closure and popular hubs.
* *(Add more specific insights based on your B6 requirements here).*

---

## Final Report
The comprehensive project report, including detailed code explanations, step-by-step screenshots, and full mathematical justifications, can be found here:
**[Project Report_[Dataset Name].pdf](reports/Project%20Report_[Dataset Name].pdf)**

---

## Author
* **Name:** `Youssef Amr | the solo dev`
* **Group:** `Fadynaaim15, Abdulluh11235, fadymelad-12, ZeeeeCS, Abdallah-M-Rashad, mandoghazal, ezz-eldin-emad`
