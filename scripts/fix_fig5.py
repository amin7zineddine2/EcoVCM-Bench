import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(r"results\tableau_consolide.csv")
df_codecs = df[df["Encodeur"].isin(["VTM", "ECM"])].copy().reset_index(drop=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.5
})

fig, ax = plt.subplots(figsize=(9, 6))
markers = {"VTM": "o", "ECM": "s"}

for codec in ["VTM", "ECM"]:
    sub = df_codecs[df_codecs["Encodeur"] == codec]
    sc = ax.scatter(
        sub["Bitrate_kbps"], sub["E_totale_J"],
        c=sub["F1_Machine_pct"], cmap="RdYlGn", vmin=0, vmax=100,
        s=140, marker=markers[codec], edgecolors="black", linewidths=1.2,
        label=f"{codec} ({'Anchor' if codec=='VTM' else 'Test'})", zorder=3
    )

offsets_vtm = [
    (-18, 28), (-10, 42), (-35, 22),
    (12, 14),  (18, 22),  (15, 26),
    (10, 14),  (22, 36),  (28, 12),
]
offsets_ecm = [
    (12, 8),   (12, 10),  (12, 8),
    (12, -4),  (12, 6),   (12, 8),
    (-75, -14),(12, 6),   (12, 8),
]

vtm_rows = df_codecs[df_codecs["Encodeur"] == "VTM"].reset_index(drop=True)
for i, r in vtm_rows.iterrows():
    dx, dy = offsets_vtm[i] if i < len(offsets_vtm) else (10, 15)
    ax.annotate(
        f"V{int(r['QP'])} ({int(r['F1_Machine_pct'])}%)",
        xy=(r["Bitrate_kbps"], r["E_totale_J"]),
        xytext=(dx, dy), textcoords="offset points",
        fontsize=8, fontweight="bold", color="#1b365d",
        arrowprops=dict(arrowstyle="-", color="gray", lw=0.7, shrinkA=0, shrinkB=4),
        zorder=4
    )

ecm_rows = df_codecs[df_codecs["Encodeur"] == "ECM"].reset_index(drop=True)
for i, r in ecm_rows.iterrows():
    dx, dy = offsets_ecm[i] if i < len(offsets_ecm) else (10, 8)
    ax.annotate(
        f"E{int(r['QP'])} ({int(r['F1_Machine_pct'])}%)",
        xy=(r["Bitrate_kbps"], r["E_totale_J"]),
        xytext=(dx, dy), textcoords="offset points",
        fontsize=8, fontweight="bold", color="#7a1c1c",
        arrowprops=dict(arrowstyle="-", color="gray", lw=0.7, shrinkA=0, shrinkB=4),
        zorder=4
    )

pareto_pts = df_codecs[df_codecs["F1_Machine_pct"] >= 80].sort_values("Bitrate_kbps")
front_x, front_y = [], []
min_e = float("inf")
for _, r in pareto_pts.iterrows():
    if r["E_totale_J"] < min_e:
        front_x.append(r["Bitrate_kbps"])
        front_y.append(r["E_totale_J"])
        min_e = r["E_totale_J"]

ax.plot(front_x, front_y, linestyle="--", color="#2ca02c", linewidth=1.6,
        label="Frontière de Pareto ($F_1 \\geq 88\\%$)", zorder=2)

cbar = plt.colorbar(sc, ax=ax)
cbar.set_label("Précision Machine $F_1$ (%)")
ax.set_xlabel("Débit binaire (kbps) — [Minimiser ←]")
ax.set_ylabel("Énergie totale du pipeline (Joules) — [Minimiser ↓]")
ax.set_title("Espace de Compromis Multi-Objectifs & Frontière de Pareto (EcoVCM-Bench)")
ax.set_xlim(30, 940)
ax.set_ylim(-10, 205)
ax.legend(loc="upper left")
plt.tight_layout()
plt.savefig(r"results\figures\fig5_frontiere_pareto.png", dpi=300)
plt.close()
print("Figure 5 mise à jour avec succès !")