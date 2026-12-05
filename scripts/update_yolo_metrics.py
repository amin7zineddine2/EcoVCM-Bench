import os
import time
import subprocess
import numpy as np
import pandas as pd
from ultralytics import YOLO

VTM_DEC = r"bin\vtm\DecoderApp.exe"
ECM_DEC = r"bin\ecm\DecoderApp.exe"
WIDTH, HEIGHT = 768, 432

def calculer_iou(b1, b2):
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (b1[2] - b1[0]) * (b1[3] - b1[1]) + (b2[2] - b2[0]) * (b2[3] - b2[1]) - inter
    return inter / u if u > 0 else 0.0

def evaluer_yolo(model, img_path, det_src=None):
    # Passe de chauffe (warmup)
    _ = model.predict(img_path, imgsz=640, conf=0.25, verbose=False)
    
    t0 = time.perf_counter()
    res = model.predict(img_path, imgsz=640, conf=0.25, verbose=False)[0]
    t_inf = time.perf_counter() - t0
    
    dets = [{
        "cls": int(b.cls[0]),
        "conf": float(b.conf[0]),
        "xyxy": b.xyxy[0].cpu().numpy()
    } for b in res.boxes]
    
    if det_src is None or len(det_src) == 0:
        return dets, t_inf, 100.0, 1.0
        
    matches, ious, used = 0, [], set()
    for dt in dets:
        best_i, best_idx = 0.0, -1
        for idx, ds in enumerate(det_src):
            if idx not in used and dt["cls"] == ds["cls"]:
                iou = calculer_iou(dt["xyxy"], ds["xyxy"])
                if iou > best_i:
                    best_i, best_idx = iou, idx
        if best_i >= 0.5:
            matches += 1
            used.add(best_idx)
            ious.append(best_i)
            
    prec = matches / len(dets) if dets else 0.0
    rec = matches / len(det_src)
    f1 = (2 * prec * rec / (prec + rec) * 100.0) if (prec + rec) > 0 else 0.0
    return dets, t_inf, f1, (float(np.mean(ious)) if ious else 0.0)

if __name__ == "__main__":
    df = pd.read_csv(r"results\tableau_consolide.csv")
    yolo = YOLO("yolov8n.pt")

    sources = {}
    for scene in df["Scene"].unique():
        png_src = f"data\\decoded_png\\src_{scene}.png"
        dets, _, _, _ = evaluer_yolo(yolo, png_src)
        sources[scene] = dets
        print(f"Source {scene} : {len(dets)} objet(s)")

    for idx, row in df.iterrows():
        if row["Encodeur"] == "Baseline_Source":
            continue
        scene = row["Scene"]
        codec = row["Encodeur"]
        qp = int(row["QP"])
        tag = f"{scene}_{codec}_qp{qp}"
        bin_in = f"data\\bitstreams\\{tag}.bin"
        yuv_dec = f"data\\decoded_png\\dec_{tag}.yuv"
        png_dec = f"data\\decoded_png\\dec_{tag}.png"

        # 1. Décodage binaire
        dec_bin = VTM_DEC if codec == "VTM" else ECM_DEC
        t0 = time.perf_counter()
        subprocess.run([dec_bin, "-b", bin_in, "-o", yuv_dec], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t_dec = time.perf_counter() - t0

        # 2. Conversion YUV 10-bit (yuv420p10le) vers PNG sans perte
        subprocess.run([
            "ffmpeg", "-y", "-s", f"{WIDTH}x{HEIGHT}", "-pix_fmt", "yuv420p10le",
            "-i", yuv_dec, "-vframes", "1", png_dec
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # 3. Inférence YOLOv8 et calcul des métriques VCM
        dets, t_inf, f1_score, iou_moy = evaluer_yolo(yolo, png_dec, sources[scene])
        p_moy = row["P_moy_W"] if row["P_moy_W"] > 0 else 15.0
        e_dec = p_moy * t_dec
        e_inf = p_moy * t_inf

        df.at[idx, "t_dec_s"] = round(t_dec, 4)
        df.at[idx, "t_inf_s"] = round(t_inf, 4)
        df.at[idx, "F1_Machine_pct"] = round(f1_score, 2)
        df.at[idx, "IoU_moy"] = round(iou_moy, 3)
        df.at[idx, "E_dec_J"] = round(e_dec, 3)
        df.at[idx, "E_inf_J"] = round(e_inf, 3)
        df.at[idx, "E_totale_J"] = round(row["E_enc_J"] + e_dec + e_inf, 2)

        print(f"[{tag}] Objets={len(dets)} | F1={f1_score:.1f}% | IoU={iou_moy:.3f} | t_dec={t_dec:.3f}s")

    df.to_csv(r"results\tableau_consolide.csv", index=False)
    print("\nMise à jour terminée dans results\\tableau_consolide.csv !")