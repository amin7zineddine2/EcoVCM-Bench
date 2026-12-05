import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs(r"results\figures", exist_ok=True)
df = pd.read_csv(r"results\tableau_consolide.csv")

# Filtrer VTM et ECM
df_codecs = df[df["Encodeur"].isin(["VTM", "ECM"])].copy()

# Moyennes par Encodeur et QP sur les 3 scènes
agg = df_codecs.groupby(["Encodeur", "QP"], as_index=False).agg({
    "Bitrate_kbps": "mean",
    "Y_PSNR_dB": "mean",
    "F1_Machine_pct": "mean",
    "IoU_moy": "mean",
    "t_enc_s": "mean",
    "t_dec_s": "mean",
    "t_inf_s": "mean",
    "E_enc_J": "mean",
    "E_dec_J": "mean",
    "E_inf_J": "mean",
    "E_totale_J": "mean"
}).sort_values(["Encodeur", "Bitrate_kbps"])

print("\n=== TABLEAU MOYEN PAR ENCODEUR ET QP ===")
print(agg.to_string(index=False))
agg.to_csv(r"results\moyennes_par_qp.csv", index=False)

plt.rcParams.update({
    "font.size": 11,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.5
})

colors = {"VTM": "#1f77b4", "ECM": "#d62728"}
markers = {"VTM": "o", "ECM": "s"}

# ---------------------------------------------------------
# FIGURE 1 : Précision Machine (F1) vs Débit (RD-Accuracy)
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 5))
for codec in ["VTM", "ECM"]:
    sub = agg[agg["Encodeur"] == codec]
    ax.plot(sub["Bitrate_kbps"], sub["F1_Machine_pct"], marker=markers[codec],
            color=colors[codec], linewidth=2.2, markersize=8,
            label=f"{codec} (Anchor)" if codec == "VTM" else f"{codec} (Test)")
    for _, r in sub.iterrows():
        offset = (12, -12) if codec == "VTM" else (-14, 9)
        ax.annotate(f"QP={int(r['QP'])}", (r["Bitrate_kbps"], r["F1_Machine_pct"]),
                    textcoords="offset points", xytext=offset, ha="center",
                    fontsize=9, fontweight="bold", color=colors[codec])

ax.axhline(100.0, color="gray", linestyle=":", linewidth=1.2, label="Baseline Source (100%)")
ax.set_xlabel("Débit binaire moyen (kbps)")
ax.set_ylabel("Précision Machine — Score $F_1$ YOLOv8 (%)")
ax.set_title("Compromis Débit – Précision Machine (VTM vs ECM)")
ax.set_xlim(110, 730)
ax.set_ylim(-5, 112)
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(r"results\figures\fig1_precision_vs_debit.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# FIGURE 2 : Qualité Signal (Y-PSNR) vs Débit (RD classique)
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 5))
for codec in ["VTM", "ECM"]:
    sub = agg[agg["Encodeur"] == codec]
    ax.plot(sub["Bitrate_kbps"], sub["Y_PSNR_dB"], marker=markers[codec],
            color=colors[codec], linewidth=2.2, markersize=8, label=codec)
    for _, r in sub.iterrows():
        offset = (12, -12) if codec == "VTM" else (-12, 8)
        ax.annotate(f"QP={int(r['QP'])}", (r["Bitrate_kbps"], r["Y_PSNR_dB"]),
                    textcoords="offset points", xytext=offset, ha="center",
                    fontsize=9, color=colors[codec])

ax.set_xlabel("Débit binaire moyen (kbps)")
ax.set_ylabel("Qualité Fidélité Signal — Y-PSNR (dB)")
ax.set_title("Courbes Débit – Distorsion Classique (Y-PSNR)")
ax.set_xlim(110, 730)
ax.legend()
plt.tight_layout()
plt.savefig(r"results\figures\fig2_psnr_vs_debit.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# FIGURE 3 : Précision Machine vs Énergie Totale (Joules)
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 5))
for codec in ["VTM", "ECM"]:
    sub = agg[agg["Encodeur"] == codec]
    ax.plot(sub["E_totale_J"], sub["F1_Machine_pct"], marker=markers[codec],
            color=colors[codec], linewidth=2.2, markersize=8, label=codec)
    for _, r in sub.iterrows():
        ax.annotate(f"QP={int(r['QP'])} ({r['E_totale_J']:.1f} J)",
                    (r["E_totale_J"], r["F1_Machine_pct"]),
                    textcoords="offset points", xytext=(7, -4), ha="left",
                    fontsize=8.5, color=colors[codec])

ax.set_xlabel("Énergie Totale du Pipeline — Enc + Déc + Inf (Joules)")
ax.set_ylabel("Précision Machine — Score $F_1$ (%)")
ax.set_title("Coût Énergétique vs Précision Machine (AMD uProf)")
ax.set_xlim(-2, 162)
ax.set_ylim(-5, 112)
ax.legend()
plt.tight_layout()
plt.savefig(r"results\figures\fig3_precision_vs_energie.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# FIGURE 4 : Décomposition des coûts (Temps & Énergie)
# ---------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
labels = [f"{r['Encodeur']}\nQP={int(r['QP'])}" for _, r in agg.iterrows()]
x = np.arange(len(labels))

ax1.bar(x, agg["E_enc_J"], label="Encodage", color="#2b5c8f")
ax1.bar(x, agg["E_dec_J"], bottom=agg["E_enc_J"], label="Décodage", color="#f28e2b")
ax1.bar(x, agg["E_inf_J"], bottom=agg["E_enc_J"] + agg["E_dec_J"], label="Inférence YOLOv8", color="#59a14f")
ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=9)
ax1.set_ylabel("Énergie moyenne par trame (Joules)")
ax1.set_title("Répartition Énergétique du Pipeline VCM")
ax1.legend()

ax2.bar(x, agg["t_dec_s"] * 1000, label="Décodage (ms)", color="#f28e2b")
ax2.bar(x, agg["t_inf_s"] * 1000, bottom=agg["t_dec_s"] * 1000, label="Inférence YOLOv8 (ms)", color="#59a14f")
ax2.set_xticks(x)
ax2.set_xticklabels(labels, fontsize=9)
ax2.set_ylabel("Latence côté récepteur (ms)")
ax2.set_title("Latence Récepteur : Décodage + Inférence")
ax2.legend()

plt.tight_layout()
plt.savefig(r"results\figures\fig4_decomposition_couts.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# FIGURE 5 : Frontières de Pareto (Débit, Énergie, Précision)
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.2, 5.5))
for codec in ["VTM", "ECM"]:
    sub = df_codecs[df_codecs["Encodeur"] == codec].reset_index(drop=True)
    sc = ax.scatter(sub["Bitrate_kbps"], sub["E_totale_J"], c=sub["F1_Machine_pct"],
                    cmap="RdYlGn", vmin=0, vmax=100, s=130, marker=markers[codec],
                    edgecolors="black", linewidths=1.2, label=codec)
    for idx, r in sub.iterrows():
        dy = 6 if codec == "ECM" else (6 + (idx % 3) * 8)
        ax.annotate(f"{codec[0]}{int(r['QP'])} ({int(r['F1_Machine_pct'])}%)",
                    (r["Bitrate_kbps"], r["E_totale_J"]),
                    textcoords="offset points", xytext=(5, dy), fontsize=7.5)

cbar = plt.colorbar(sc, ax=ax)
cbar.set_label("Précision Machine $F_1$ (%)")
ax.set_xlabel("Débit binaire (kbps) — [Minimiser ←]")
ax.set_ylabel("Énergie totale du pipeline (Joules) — [Minimiser ↓]")
ax.set_title("Espace de Compromis Multi-Objectifs & Frontière de Pareto (EcoVCM-Bench)")
ax.set_xlim(60, 920)
ax.set_ylim(-8, 205)
ax.legend(loc="upper left")
plt.tight_layout()
plt.savefig(r"results\figures\fig5_frontiere_pareto.png", dpi=300)
plt.close()

print("\nLes 5 figures haute résolution (300 DPI) ont été générées dans results\\figures\\ !")