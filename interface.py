import base64
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2

from sift_detector import load_image
from multi_object_detection import detect_all_objects, reference_features
from object_localization import draw_polygon

BG, CARD, ACCENT, TEXT = "#1e2430", "#2b3345", "#4cc38a", "#f2f4f8"
COLORS = [(0, 255, 0), (255, 128, 0), (0, 0, 255),
          (255, 255, 0), (255, 0, 255), (0, 255, 255)]

scene = None
result = None
detections = []


def show(image):
    """Affiche une image OpenCV, réduite si elle est trop grande."""
    h, w = image.shape[:2]
    scale = min(1.0, 900 / w, 520 / h)
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale)
    _, png = cv2.imencode(".png", image)
    photo = tk.PhotoImage(data=base64.b64encode(png.tobytes()))
    panel.config(image=photo)
    panel.image = photo


def open_scene():
    global scene, result, detections
    path = filedialog.askopenfilename(
        filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp")])
    if not path:
        return
    try:
        scene = load_image(path)
    except FileNotFoundError as error:
        messagebox.showerror("Erreur", str(error))
        return
    result, detections = None, []
    listbox.delete(0, tk.END)
    show(scene)
    status.config(text="Scène chargée. Lancez la détection.")


def detect():
    global result, detections
    if scene is None:
        messagebox.showinfo("Info", "Choisissez d'abord une image.")
        return
    status.config(text="Détection en cours...")
    root.update()
    start = time.time()
    detections = detect_all_objects(scene)
    duration = time.time() - start

    result = scene
    listbox.delete(0, tk.END)
    for i, d in enumerate(detections):
        result = draw_polygon(result, d["polygon"],
                              color=COLORS[i % len(COLORS)],
                              label=d["object_name"])
        listbox.insert(tk.END, f"{d['object_name']}  ({d['num_inliers']} inliers)")
    show(result)
    status.config(text=f"{len(detections)} objet(s) détecté(s) en {duration:.1f} s. "
                       "Cliquez sur un nom pour voir ses correspondances.")


def show_matches(event=None):
    """Correspondances validées par RANSAC pour l'objet choisi."""
    selection = listbox.curselection()
    if not selection:
        return
    i = selection[0]
    d = detections[i]
    res = d["match_result"]
    reference = reference_features(d["reference_path"])[0]
    target = draw_polygon(scene, d["polygon"], color=COLORS[i % len(COLORS)])
    show(cv2.drawMatches(
        reference, res["keypoints_ref"], target, res["keypoints_scene"],
        res["good_matches"], None, matchColor=COLORS[i % len(COLORS)],
        matchesMask=[int(v) for v in d["mask"]],
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS))


def show_all():
    if result is not None:
        show(result)


def save():
    if result is None:
        messagebox.showinfo("Info", "Lancez d'abord une détection.")
        return
    path = filedialog.asksaveasfilename(defaultextension=".png",
                                        filetypes=[("PNG", "*.png")])
    if path:
        ok, png = cv2.imencode(".png", result)
        png.tofile(path)  # fonctionne aussi avec des accents
        status.config(text=f"Résultat enregistré : {path}")


def button(parent, text, command):
    tk.Button(parent, text=text, command=command, bg=ACCENT, fg=BG,
              relief="flat", padx=12, pady=4).pack(side="left", padx=5)


root = tk.Tk()
root.title("Projet_TAI_SIFT")
root.configure(bg=BG)

tk.Label(root, text="Reconnaissance et localisation d'objets", bg=BG, fg=TEXT,
         font=("Segoe UI", 18, "bold")).pack(pady=(12, 2))
tk.Label(root, text="SIFT  →  Lowe  →  RANSAC + homographie  →  NMS",
         bg=BG, fg=ACCENT, font=("Segoe UI", 11)).pack()

bar = tk.Frame(root, bg=BG)
bar.pack(pady=10)
button(bar, "Ouvrir une scène", open_scene)
button(bar, "Détecter les objets", detect)
button(bar, "Vue d'ensemble", show_all)
button(bar, "Enregistrer", save)

body = tk.Frame(root, bg=BG)
body.pack(padx=10)
panel = tk.Label(body, bg=CARD)
panel.pack(side="left")
side = tk.Frame(body, bg=BG)
side.pack(side="left", fill="y", padx=(10, 0))
tk.Label(side, text="Objets détectés", bg=BG, fg=TEXT,
         font=("Segoe UI", 11, "bold")).pack(anchor="w")
listbox = tk.Listbox(side, width=30, bg=CARD, fg=TEXT, relief="flat",
                     selectbackground=ACCENT)
listbox.pack(fill="y", expand=True)
listbox.bind("<<ListboxSelect>>", show_matches)

status = tk.Label(root, text="Ouvrez une image de scène.", bg=BG, fg=TEXT)
status.pack(pady=(8, 2))
tk.Label(root, text="Prochaine étape : évaluation (Precision, Recall, F1, IoU)",
         bg=BG, fg="#9aa5b8").pack(pady=(0, 8))
root.mainloop()