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

**Task:** predict the binary `mature` label of each Twitch user (positive class = `mature=True`). One stratified 80/20 split (`random_state=42`) is shared by every experiment: 5,700 training nodes, 1,426 test nodes.

**Model Chosen:** `Logistic Regression` (`C=0.1`, no class weighting) — selected by 5-fold cross-validated positive-class F1 on the Before-SNA features (**0.6482 ± 0.0124**). Random Forest was the close second (0.6311 ± 0.0159) and is kept as the comparison model.

| Model | Feature Set | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | Before SNA | 0.5968 | 0.6201 | 0.6735 | 0.6457 | 0.6325 |
| Logistic Regression | After SNA | **0.6038** | 0.6279 | 0.6722 | **0.6493** | 0.6379 |
| Random Forest | Before SNA | 0.5996 | 0.6332 | 0.6324 | 0.6328 | 0.6473 |
| Random Forest | After SNA | 0.6066 | **0.6456** | 0.6183 | 0.6316 | **0.6489** |
| *Majority baseline* | — | *0.5456* | *0.5456* | *1.0000* | *0.7060* | — |

**Key Insights:**
* **No measurable gain from network structure:** adding the seven SNA features changes accuracy by +0.70 points for both models, while F1 moves +0.36 points for Logistic Regression and −0.11 points for Random Forest. A paired McNemar test on the same test nodes finds no significant difference (p = 0.363 and p = 0.563), and every difference is smaller than the ±2.5-point 95% confidence interval of a single split. The honest conclusion is a null result, not a small improvement.
* **Both models beat the baseline, but modestly:** they exceed majority-class accuracy by 5.4–6.1 points, reach ROC-AUC 0.63–0.65 and balanced accuracy ≈ 0.59–0.61. The majority baseline's higher F1 (0.706) is an artefact of the positive class also being the majority class, not better classification — it never predicts `False`.
* **Model choice depends on the criterion:** Logistic Regression wins on positive-class F1 and accuracy, Random Forest on ROC-AUC; on the held-out set the two are statistically indistinguishable (McNemar p = 0.859).
* **Feature importance and interpretation** (which attributes carry the signal, and why the structural columns contribute little) are reported in Section 9.

Full evaluation: [`reports/Section_Eight_Evaluation.md`](reports/Section_Eight_Evaluation.md) · code: [`notebooks/PartB_ML.ipynb`](notebooks/PartB_ML.ipynb) · figures: [`images/section8_roc_curves.png`](images/section8_roc_curves.png), [`images/section8_confusion_matrices.png`](images/section8_confusion_matrices.png)

---

## Final Report
The comprehensive project report, including detailed code explanations, step-by-step screenshots, and full mathematical justifications, can be found here:
**[Project Report_[Dataset Name].pdf](reports/Project%20Report_[Dataset Name].pdf)**

---

## Author
* **Name:** `Youssef Amr | the solo dev`
* **Group:** `Fadynaaim15, Abdulluh11235, fadymelad-12, ZeeeeCS, Abdallah-M-Rashad, mandoghazal, ezz-eldin-emad`
