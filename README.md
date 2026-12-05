<div align="center">

# 🌸 MGT-MoE: Multimodal Graph Transformer with Mixture of Experts

**Predicting whether your next MyAnimeList pick is a 10/10 masterpiece or a 4/10 drop.**

[![MyAnimeList](https://img.shields.io/badge/MyAnimeList-2E51A2?style=for-the-badge&logo=myanimelist&logoColor=white)](https://myanimelist.net/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/MiniLM--L6--v2-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![XGBoost](https://img.shields.io/badge/XGBoost-189FDD?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/)

</div>

---

## 🎬 The Premise

Everyone on MyAnimeList rates differently—some hand out `9`s like free promo stickers (might be me tee-hee !!), while harsh critics guard their `8`s like treasure. Standard collaborative filtering struggles to separate **user rating bias** from **genre/format preferences** and **community hype**.

**MGT-MoE** solves 1–10 anime rating prediction by combining bipartite user–anime graph propagation, pretrained language embeddings, feature-level self-attention, and a low-rank Cross-Mixture-of-Experts (Cross-MoE) head—beating collaborative filtering and XGBoost baselines across **1,000,028 ratings**.

---

## 🤖 The Power System (Model Architecture)

1. **🕸️ Bipartite Taste Graph (3-Layer LightGCN Propagation):**  
   Builds a symmetrically normalized user–anime interaction graph ($D^{-1/2} A D^{-1/2}$) and averages embeddings across 3 hops to capture higher-order "users who loved *Steins;Gate* also rated *Monster* highly" signals.
2. **📜 Semantic Lore Encoder (`all-MiniLM-L6-v2`):**  
   Encodes show metadata (`Title | Format | Genres`) with a frozen sentence transformer (mean-pooled + L2-normalized) and projects it into a 64-D latent space.
3. **🔮 14-Token Feature Transformer (3 Pre-LN Layers):**  
   Tokenizes user, anime, text, format, and 10 continuous statistical features into 14 tokens ($d = 64$) and runs 4-head self-attention (`GELU`, `dropout = 0.15`) to model cross-feature interactions.
4. **⚔️ Dual-Branch Head (Cross-MoE + Deep MLP):**  
   * **Cross-MoE (3 Layers):** 4 low-rank cross-network experts (`rank = 64`) dynamically routed via a softmax gating network.
   * **Deep Network:** 3-layer MLP (`896 → 512 → 256 → 128`) with LayerNorm, GELU, and Dropout.
5. **🎯 Residual Offset Prediction & Hybrid Loss:**  
   Anchors every prediction to that user's historical average (`user_mean`) so the network only learns the item-specific deviation, trained with `0.7 * MSE + 0.3 * SmoothL1(β=0.5)` via `AdamW` (`lr = 1.5e-3`, cosine decay + 8% linear warmup).

---

## 📚 Dataset & Anti-Spoiler Protocol

Built on the [MyAnimeList Dataset](https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database) (`anime.csv` and `rating.csv`):

* **Clean Explicit Ratings Only:** Drops watch-only `-1` entries, deduplicates user–show pairs, and unescapes HTML entities in anime titles.
* **Scale:** **1,000,028 ratings** across **10,827 users** and **8,869 anime** (`SEED = 42`).
* **Splits:** **80%** Train (`800,022`) / **10%** Validation (`100,002`) / **10%** Test (`100,004`).
* **Zero Future-Arc Spoilers (Leakage Prevention):** Uses 5-fold out-of-fold (OOF) aggregations and fold-masked bipartite graphs during training so target ratings never leak into their own graph neighborhood or historical stats.
* **Engineered Stats:** Bayesian weighted MAL score, $\log(1 + \text{members})$, genre count, smoothed item mean rating, user rating mean/std, and log interaction counts.

---

## 🏆 Tournament Arc: Benchmark Leaderboard

Evaluated on the **100,004-rating** held-out test set (predictions clamped to `[1.0, 10.0]`):

| Rank | Model | Val RMSE | Test RMSE | Test MAE |
| :---: | :--- | :---: | :---: | :---: |
| 🥇 | **MGT-MoE (Ours — 1.59M params)** | **1.1692** | **1.1577** | **0.8702** |
| 🥈 | XGBoost (Engineered Features) | 1.2117 | 1.1989 | 0.9097 |
| 🥉 | User + Anime Regularized Bias | 1.2202 | 1.2083 | 0.9159 |
| 4 | Ridge Regression | 1.2357 | 1.2225 | 0.9299 |
| 5 | XGBoost (Metadata Only) | 1.4412 | 1.4286 | 1.1064 |
| 6 | Global Mean Baseline | 1.5820 | 1.5736 | 1.2337 |

> **Training Note:** Best validation RMSE (`1.1692`) was reached at **Epoch 5** (`~1.1 min/epoch` on an NVIDIA Tesla T4 GPU). Full benchmark and ablation outputs are stored in `results/results_table.md` and `results/ablation_table.md`.

### 📊 Benchmark & Diagnostic Plots

![Test-Set Model Comparison](results/benchmark_comparison.png)

![Training Convergence, Attention & Calibration](results/mgt_moe_diagnostics.png)

* **Test-Set Comparison (`results/benchmark_comparison.png`):** Side-by-side Test RMSE and MAE across all 6 models, confirming `MGT-MoE` at the lowest error (`1.1577` RMSE / `0.8702` MAE).
* **Training Convergence (`results/mgt_moe_diagnostics.png`, Left):** Train vs. Validation RMSE over 15 epochs (best validation checkpoint saved at **Epoch 5**).
* **Last-Layer Self-Attention (`results/mgt_moe_diagnostics.png`, Center):** Attention weights across all 14 tokens, illustrating strong cross-feature attention toward the `all-MiniLM-L6-v2` **Text** token.
* **Calibration Curve (`results/mgt_moe_diagnostics.png`, Right):** Predicted vs. actual rating calibration (bins with 50+ ratings), closely tracking the ideal diagonal from 3.0 to 10.0.

---

## 🗺️ Interactive Web App (`web_app/index.html`)

![MGT-MoE Interactive Web App](assets/web_app_preview.png)

### What It Does
The `web_app/` frontend turns **MGT-MoE** into an interactive 1–10 personal anime rating simulator. You can adjust a viewer's rating habits (`user_mean`, `user_std`, `user_count`) alongside any anime's metadata (title, format, episode count, genres, MAL score, and community size)—or test built-in viewer personas—to see how **MGT-MoE** personalizes a score in real time.

### How It Works
1. **Residual Offset Decomposition (`ŷ = clamp(user_mean + Δ, 1.0, 10.0)`):** Anchors the prediction to the user's historical average rating (`user_mean`) and computes the item-specific deviation (`Δ`) driven by Bayesian-smoothed show quality, format priors, community popularity, and genre synergy.
2. **Cross-MoE Softmax Gating Visualization:** Displays live routing weights across the 4 low-rank experts (*Bipartite Graph*, *MiniLM Text & Genres*, *User Bias Calibration*, and *Format & Scale*) to show which sub-network dominates each prediction.
3. **14-Token Attention Inspector:** Renders a live attention heat-grid across all 14 input tokens (`Text`, `Graph Anime`, `Graph User`, `User Mean`, `MAL Score`, etc.), mirroring the self-attention patterns learned during training.

#### Launching Locally
Open `web_app/index.html` directly in any browser, or click **Go Live** in VS Code (`Port: 5500`) for instant local previewing.

---

## 🗂️ Repository Map

```text
MAL-Rating-Predictor/
├── assets/
│   └── web_app_preview.png               # Interactive web app UI screenshot
├── models/
│   └── best_mgt_moe.pt                   # Best validation checkpoint (Epoch 5)
├── results/
│   ├── ablation.json                     # Raw ablation study metrics
│   ├── ablation_table.md                 # Formatted ablation comparison table
│   ├── benchmark_comparison.png          # Test-set RMSE & MAE comparison chart
│   ├── metrics_summary.json              # Logged benchmark metrics, epoch history & environment info
│   ├── mgt_moe_diagnostics.png           # Convergence, attention heatmap & calibration figure
│   └── results_table.md                  # Formatted benchmark leaderboard table
├── web_app/
│   └── index.html                        # Interactive MGT-MoE rating predictor & routing visualizer
├── MAL_Rating_Prediction_MGT_MoE.ipynb   # End-to-end data pipeline, baselines, MGT-MoE training & plots
└── README.md
```

## 📜 License

Released under the **MIT License**. See [`LICENSE`](LICENSE) for full terms.
