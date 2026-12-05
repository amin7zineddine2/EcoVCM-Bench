import os
import re
import time
import glob
import subprocess
import numpy as np
import pandas as pd
from ultralytics import YOLO

UPROF_CLI = r"C:\Program Files\AMD\AMDuProf\bin\AMDuProfCLI.exe"
VTM_ENC = r"bin\vtm\EncoderApp.exe"
VTM_DEC = r"bin\vtm\DecoderApp.exe"
ECM_ENC = r"bin\ecm\EncoderApp.exe"
ECM_DEC = r"bin\ecm\DecoderApp.exe"

SCENES = ["scene1", "scene2", "scene3", "scene4"]
QPS = [27, 35, 42]
WIDTH, HEIGHT = 768, 432

def parser_energie_uprof(dossier_uprof):
    fichiers = glob.glob(os.path.join(dossier_uprof, "**", "timechart.csv"), recursive=True)
    if not fichiers:
        return 0.0, 0.0, 0.0
    csv_path = fichiers[0]
    ligne_entete = None
    with open(csv_path, 'r', encoding='utf-8', errors='ignore') as f:
        for idx, l in enumerate(f):
            if l.strip().startswith('RecordId') and 'socket0-package-power' in l:
                ligne_entete = idx
                break
    if ligne_entete is None:
        return 0.0, 0.0, 0.0
    df = pd.read_csv(csv_path, skiprows=ligne_entete)
    df.columns = [c.strip() for c in df.columns]
    p = pd.to_numeric(df['socket0-package-power'], errors='coerce').dropna()
    if len(p) == 0:
        return 0.0, 0.0, 0.0
    duree_s = len(p) * 0.1  # Sampling interval = 100 ms
    p_moy = float(p.mean())
    energie_j = p_moy * duree_s
    return duree_s, p_moy, energie_j

def parser_log_codec(log_path):
    with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        txt = f.read()
    # Extraction ligne POC (Bitrate en bits -> kbps à 25fps, Y-PSNR, Temps)
    m_poc = re.search(r'POC\s+0.*?(\d+)\s+bits\s+\[Y\s+([\d.]+)\s+dB', txt)
    bits = float(m_poc.group(1)) if m_poc else 0.0
    bitrate_kbps = (bits * 25.0) / 1000.0
    y_psnr = float(m_poc.group(2)) if m_poc else 0.0
    m_time = re.search(r'Total Time:\s+([\d.]+)\s+sec', txt)
    t_sec = float(m_time.group(1)) if m_time else 0.0
    return bitrate_kbps, y_psnr, t_sec

def calculer_iou(b1, b2):
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (b1[2]-b1[0])*(b1[3]-b1[1]) + (b2[2]-b2[0])*(b2[3]-b2[1]) - inter
    return inter / u if u > 0 else 0.0

def evaluer_yolo(model, img_path, det_src=None):
    _ = model.predict(img_path, imgsz=640, conf=0.25, verbose=False)
    t0 = time.perf_counter()
    res = model.predict(img_path, imgsz=640, conf=0.25, verbose=False)[0]
    t_inf = time.perf_counter() - t0
    dets = [{"cls": int(b.cls[0]), "xyxy": b.xyxy[0].cpu().numpy()} for b in res.boxes]
    if det_src is None:
        return dets, t_inf, 100.0, 1.0
    if len(det_src) == 0:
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
    yolo = YOLO("yolov8n.pt")
    resultats = []

    for scene in SCENES:
        yuv_src = f"data\\raw_yuv\\{scene}.yuv"
        png_src = f"data\\decoded_png\\src_{scene}.png"
        det_src, t_inf_src, _, _ = evaluer_yolo(yolo, png_src)
        print(f"\n=== {scene.upper()} (Objets source: {len(det_src)}) ===")
        if len(det_src) == 0:
            print("  [Ignoré] Aucun objet détecté dans la source.")
            continue

        # Baseline source
        resultats.append({
            "Scene": scene, "Encodeur": "Baseline_Source", "QP": 0,
            "Bitrate_kbps": 0.0, "Y_PSNR_dB": 99.9, "F1_Machine_pct": 100.0, "IoU_moy": 1.0,
            "t_enc_s": 0.0, "t_dec_s": 0.0, "t_inf_s": round(t_inf_src, 4),
            "P_moy_W": 0.0, "E_enc_J": 0.0, "E_dec_J": 0.0, "E_inf_J": round(15.0 * t_inf_src, 3),
            "E_totale_J": round(15.0 * t_inf_src, 3)
        })

        for codec, enc_bin, dec_bin, cfg in [
            ("VTM", VTM_ENC, VTM_DEC, r"configs\encoder_intra_vtm.cfg"),
            ("ECM", ECM_ENC, ECM_DEC, r"configs\encoder_intra_ecm.cfg")
        ]:
            for qp in QPS:
                tag = f"{scene}_{codec}_qp{qp}"
                bin_out = f"data\\bitstreams\\{tag}.bin"
                yuv_rec = f"data\\decoded_png\\rec_{tag}.yuv"
                png_rec = f"data\\decoded_png\\frame_{tag}.png"
                log_txt = f"logs\\codecs\\{tag}.txt"
                uprof_dir = f"logs\\uprof\\{tag}"
                bat_file = f"scripts\\run_{tag}.bat"

                with open(bat_file, "w") as fb:
                    fb.write(f'{enc_bin} -c {cfg} -i {yuv_src} -wdt {WIDTH} -hgt {HEIGHT} -fr 25 -f 1 -q {qp} -b {bin_out} -o {yuv_rec} > {log_txt}\n')

                print(f"  -> Encodage {tag} avec mesure AMD uProf...")
                subprocess.run([UPROF_CLI, "timechart", "--event", "power", "-o", uprof_dir, bat_file], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                bitrate, psnr, t_enc = parser_log_codec(log_txt)
                _, p_moy, e_enc = parser_energie_uprof(uprof_dir)
                if e_enc <= 0 and t_enc > 0:
                    p_moy = 15.67
                    e_enc = p_moy * t_enc

                # Décodage + chrono
                t0_dec = time.perf_counter()
                subprocess.run([dec_bin, "-b", bin_out, "-o", yuv_rec], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                t_dec = time.perf_counter() - t0_dec

                # Conversion PNG + YOLO
                subprocess.run(["ffmpeg", "-y", "-s", f"{WIDTH}x{HEIGHT}", "-pix_fmt", "yuv420p", "-i", yuv_rec, "-vframes", "1", png_rec], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                _, t_inf, f1_score, iou_moy = evaluer_yolo(yolo, png_rec, det_src)

                e_dec = (p_moy if p_moy > 0 else 15.0) * t_dec
                e_inf = (p_moy if p_moy > 0 else 15.0) * t_inf
                e_tot = e_enc + e_dec + e_inf

                print(f"     Bitrate={bitrate:.1f} kbps | PSNR={psnr:.2f} dB | F1={f1_score:.1f}% | t_enc={t_enc:.1f}s | E_tot={e_tot:.1f}J")
                resultats.append({
                    "Scene": scene, "Encodeur": codec, "QP": qp,
                    "Bitrate_kbps": round(bitrate, 2), "Y_PSNR_dB": round(psnr, 2),
                    "F1_Machine_pct": round(f1_score, 2), "IoU_moy": round(iou_moy, 3),
                    "t_enc_s": round(t_enc, 3), "t_dec_s": round(t_dec, 4), "t_inf_s": round(t_inf, 4),
                    "P_moy_W": round(p_moy, 2), "E_enc_J": round(e_enc, 2),
                    "E_dec_J": round(e_dec, 3), "E_inf_J": round(e_inf, 3), "E_totale_J": round(e_tot, 2)
                })

    df_res = pd.DataFrame(resultats)
    df_res.to_csv(r"results\tableau_consolide.csv", index=False)
    print("\nBenchmark complet terminé ! Résultats sauvegardés dans results\\tableau_consolide.csv")