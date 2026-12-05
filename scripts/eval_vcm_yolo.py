import time
import numpy as np
from ultralytics import YOLO

def calculer_iou(box1, box2):
    x1, y1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    x2, y2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0

def evaluer_image(model, chemin_img):
    # Passe de chauffe (warmup)
    _ = model.predict(chemin_img, imgsz=640, conf=0.25, verbose=False)
    
    t0 = time.perf_counter()
    results = model.predict(chemin_img, imgsz=640, conf=0.25, verbose=False)[0]
    t_inf = time.perf_counter() - t0
    
    detections = [{
        "cls": int(box.cls[0]),
        "label": model.names[int(box.cls[0])],
        "conf": float(box.conf[0]),
        "xyxy": box.xyxy[0].cpu().numpy()
    } for box in results.boxes]
    return detections, t_inf

def comparer_a_source(det_source, det_test, seuil_iou=0.5):
    if len(det_source) == 0:
        return {"precision": 1.0, "rappel": 1.0, "f1": 1.0, "iou_moy": 1.0}
    matches, ious, utilises = 0, [], set()
    for d_t in det_test:
        meilleur_iou, meilleur_idx = 0.0, -1
        for idx, d_s in enumerate(det_source):
            if idx not in utilises and d_t["cls"] == d_s["cls"]:
                iou = calculer_iou(d_t["xyxy"], d_s["xyxy"])
                if iou > meilleur_iou:
                    meilleur_iou, meilleur_idx = iou, idx
        if meilleur_iou >= seuil_iou:
            matches += 1
            utilises.add(meilleur_idx)
            ious.append(meilleur_iou)
    precision = matches / len(det_test) if len(det_test) > 0 else 0.0
    rappel = matches / len(det_source)
    f1 = 2 * precision * rappel / (precision + rappel) if (precision + rappel) > 0 else 0.0
    return {"precision": precision, "rappel": rappel, "f1": f1, "iou_moy": float(np.mean(ious)) if ious else 0.0}

if __name__ == "__main__":
    modele = YOLO("yolov8n.pt")
    images = {
        "Baseline Source": r"data\decoded_png\frame_source.png",
        "VTM (Anchor QP=32)": r"data\decoded_png\frame_vtm_qp32.png",
        "ECM (Test QP=32)": r"data\decoded_png\frame_ecm_qp32.png"
    }

    det_src, t_src = evaluer_image(modele, images["Baseline Source"])
    print(f"\n[Baseline Source] Objets détectés : {len(det_src)} | Temps inférence : {t_src*1000:.1f} ms")
    for d in det_src:
        print(f"   - {d['label']} (conf={d['conf']:.2f})")

    print("\n--- RÉSULTATS VCM (PRÉCISION MACHINE) ---")
    for nom, chemin in list(images.items())[1:]:
        det, t_inf = evaluer_image(modele, chemin)
        sc = comparer_a_source(det_src, det)
        print(f"[{nom}] Objets: {len(det)}/{len(det_src)} | Temps inf: {t_inf*1000:.1f} ms | Précision: {sc['precision']*100:.1f}% | Rappel: {sc['rappel']*100:.1f}% | F1: {sc['f1']*100:.1f}% | IoU: {sc['iou_moy']:.3f}")