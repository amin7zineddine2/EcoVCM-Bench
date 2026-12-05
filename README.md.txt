(
echo # EcoVCM-Bench — Compromis Qualité / Débit / Temps / Énergie pour le Video Coding for Machines
echo.
echo ## 1. Description du projet
echo Benchmark reproductible évaluant le compromis multi-objectifs entre la fidélité signal ^(Y-PSNR^), la précision d'une tâche de vision par ordinateur ^(YOLOv8n, score F1 et IoU^), le débit binaire ^(kbps^), le temps d'exécution et la consommation énergétique CPU ^(Joules via AMD uProf^) entre **VTM** ^(Anchor^) et **ECM** ^(Test^).
echo.
echo ## 2. Environnement matériel et logiciel
echo - **Processeur :** AMD Ryzen 7 ^(PC portable Lenovo Legion, Windows 11^)
echo - **Télémétrie énergétique :** AMD uProf CLI v5.2.431.0 ^(`timechart --event power`, compteur `socket0-package-power`^)
echo - **Codecs compilés :** VVCSoftware_VTM et ECM ^(CMake / Visual Studio 2026, Release x64^)
echo - **Tâche machine :** Détection d'objets avec `ultralytics` YOLOv8n ^(`imgsz=640`, `conf=0.25`, seuil `IoU >= 0.5`^)
echo.
echo ## 3. Arborescence du dépôt
echo - `bin/` : Exécutables `EncoderApp.exe` et `DecoderApp.exe` pour VTM et ECM
echo - `configs/` : Fichiers de configuration intra exacts ^(`encoder_intra_vtm.cfg`, `encoder_intra_ecm.cfg`^)
echo - `data/` : Séquences YUV sources ^(`768x432`, `yuv420p`^), flux compressés ^(`.bin`^) et reconstructions PNG ^(`yuv420p10le`^)
echo - `logs/` : Journaux bruts des codecs et fichiers `timechart.csv` AMD uProf
echo - `scripts/` : Orchestration complète ^(`run_full_benchmark.py`, `update_yolo_metrics.py`, `generer_graphes_pareto.py`^)
echo - `results/` : Tableaux consolidés ^(`.csv`^) et figures haute résolution 300 DPI ^(`results/figures/`^)
echo - `report/` : Rapport scientifique complet en LaTeX ^(`rapport_ecovcm.tex`^)
echo.
echo ## 4. Commandes de reproduction
echo 1. Exécuter les encodages VTM/ECM et l'acquisition uProf : `python scripts\run_full_benchmark.py`
echo 2. Décoder les flux 10-bit et évaluer YOLOv8 : `python scripts\update_yolo_metrics.py`
echo 3. Générer les courbes Débit-Précision et Frontières de Pareto : `python scripts\generer_graphes_pareto.py`
) > README.md