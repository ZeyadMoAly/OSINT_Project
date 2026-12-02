from contextlib import ExitStack
from datetime import datetime
import hashlib
import json
from pathlib import Path
from queue import Empty, Queue
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import uuid

from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageTk

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / ".runtime" / "model"
VIDEOS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


PRESETS = ("person", "car", "bicycle", "backpack", "bus", "cat", "dog",
           "bottle", "chair", "laptop", "keyboard", "cell phone")



class Detector:
    def __init__(self):
        if not (MODEL / "model.safetensors").is_file():
            raise RuntimeError("Open START.cmd once with internet to prepare the model.")
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            MODEL, local_files_only=True, use_safetensors=True
        ).eval()

    def boxes(self, image, query):
        
        prompt = query.strip().lower().rstrip(".") + "."
        inputs = self.processor(images=image, text=prompt, return_tensors="pt")
        with self.torch.inference_mode():
            output = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            output, inputs.input_ids, box_threshold=0.35, text_threshold=0.25,
            target_sizes=[(image.height, image.width)]
        )[0]
        
        return result["boxes"].tolist()



def mark(image, boxes):
    draw = ImageDraw.Draw(image)
    width = max(2, min(image.size) // 150)
    count = 0
    for x1, y1, x2, y2 in boxes:
        x1, x2 = max(0, round(x1)), min(image.width - 1, round(x2))
        y1, y2 = max(0, round(y1)), min(image.height - 1, round(y2))
        if x2 > x1 and y2 > y1:
            draw.rectangle((x1, y1, x2, y2), outline="#16edab", width=width)
            count += 1
    return count



def process(source, query, detector, progress, output_dir=None, ffmpeg=None):
    output_dir = output_dir or ROOT / "results"
    output_dir.mkdir(exist_ok=True, parents=True)
    is_video = source.suffix.lower() in VIDEOS
    if not is_video and source.suffix.lower() not in IMAGES:
        raise ValueError("Choose a supported image or video.")
    name = source.stem[:70] + "-" + uuid.uuid4().hex[:12]
    target = output_dir / (name + (".mp4" if is_video else ".png"))
    temp = target.with_name(name + ".partial" + target.suffix)
    try:
        if is_video:
            if ffmpeg is None:
                from imageio_ffmpeg import get_ffmpeg_exe
                ffmpeg = get_ffmpeg_exe()
            preview, status = video(source, temp, detector, query, progress, ffmpeg)
        else:
            with Image.open(source) as original:
                preview = ImageOps.exif_transpose(original).convert("RGB")
            count = mark(preview, detector.boxes(preview, query))
            preview.save(temp)
            status = f"{count} matching box(es)." if count else "No match found."
        temp.replace(target)
        preview.thumbnail((880, 460))
        return target, preview, status
    finally:
        temp.unlink(missing_ok=True)



def video_frames(pipe):
    
    while True:
        magic = pipe.readline()
        if not magic:
            return
        if magic != b"P6\n":
            raise ValueError("Unexpected video frame format.")
        w, h = map(int, pipe.readline().split())
        if pipe.readline().strip() != b"255":
            raise ValueError("Unexpected video color depth.")
        data = pipe.read(w * h * 3)
        if len(data) != w * h * 3:
            raise ValueError("Incomplete video frame.")
        yield Image.frombytes("RGB", (w, h), data)


def stop_process(process):
    if process.poll() is None:
        process.kill()
    process.wait()
    for stream in (process.stdout, process.stdin):
        if stream and not stream.closed:
            stream.close()


def video(source, target, detector, query, progress, ffmpeg):
    base = [ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error"]
    rate = 4
    options = dict(creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    with ExitStack() as stack:
        errors = stack.enter_context(tempfile.TemporaryFile())
        def launch(args, **pipes):
            process = subprocess.Popen(base + args, stderr=errors, **pipes, **options)
            stack.callback(stop_process, process)
            return process

        decode = launch(["-xerror", "-i", str(source), "-map", "0:v:0", "-vf",
                         f"fps={rate}:round=up,scale='min(960,iw)':-2",
                         "-f", "image2pipe", "-c:v", "ppm", "-"], stdout=subprocess.PIPE)
        encode = None
        matched = total = 0
        preview = None
        for frame in video_frames(decode.stdout):
            if encode is None:
                encode = launch(["-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                 "-s", f"{frame.width}x{frame.height}", "-r", str(rate),
                                 "-i", "-", "-i", str(source), "-map", "0:v:0",
                                 "-map", "1:a:0?", "-c:v", "libx264", "-vf",
                                 "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
                                 "-c:a", "aac", "-movflags", "+faststart", str(target)],
                                stdin=subprocess.PIPE)
            count = mark(frame, detector.boxes(frame, query))
            if preview is None or (count and not matched):
                preview = frame.copy()
            matched += int(count > 0)
            total += 1
            encode.stdin.write(frame.tobytes())
            progress(f"Processed {total / rate:.2f} seconds  |  Frame {total}")
        if decode.wait() or encode is None:
            raise ValueError("Could not decode the video. Try a playable MP4 file.")
        encode.stdin.close()
        if encode.wait():
            raise OSError("Video export failed. Check available disk space.")
        message = f"Matches in {matched} of {total} sampled frames." if matched else "No match found in the sampled frames."
        return preview, message


def report_font(size, bold=False):
    names = ["segoeuib.ttf" if bold else "segoeui.ttf", "arialbd.ttf" if bold else "arial.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def wrapped_lines(draw, text, font, width):
    lines = []
    for paragraph in text.splitlines() or [""]:
        current = ""
        for word in paragraph.split():
            trial = f"{current} {word}".strip()
            if current and draw.textlength(trial, font=font) > width:
                lines.append(current)
                current = word
            else:
                current = trial
        lines.append(current)
    return lines


def region_position(box, image_size):
    x1, y1, x2, y2 = box
    x = (x1 + x2) / (2 * image_size[0])
    y = (y1 + y2) / (2 * image_size[1])
    vertical = "upper" if y < 1/3 else "lower" if y > 2/3 else "middle"
    horizontal = "left" if x < 1/3 else "right" if x > 2/3 else "center"
    return f"{vertical} {horizontal} of the source image"


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_report_pdf(source, original, regions, details, target):
    """Write one A4 page per selected crop, keeping its text beside the photo."""
    if not regions:
        raise ValueError("Select at least one area for the report.")
    size = (1240, 1754)
    pages = []
    source_hash = file_sha256(source)
    for number, (box, detail) in enumerate(zip(regions, details), 1):
        page = Image.new("RGB", size, "#f7f9fb")
        draw = ImageDraw.Draw(page)
        title_font, heading_font = report_font(44, True), report_font(30, True)
        body_font, small_font = report_font(24), report_font(19)
        draw.rectangle((0, 0, size[0], 28), fill="#167d74")
        draw.text((80, 76), "FrameFind | Visual evidence", font=title_font, fill="#142a35")
        draw.text((80, 146), f"Source: {source.name}", font=small_font, fill="#536773")
        draw.text((80, 179), f"Created: {datetime.now():%Y-%m-%d %H:%M}    Item {number} of {len(regions)}", font=small_font, fill="#536773")
        draw.line((80, 235, 1160, 235), fill="#cbd7dd", width=2)
        label = detail.get("label", "").strip() or f"Selected item {number}"
        draw.text((80, 277), label[:55], font=heading_font, fill="#142a35")
        crop = original.crop(box)
        crop.thumbnail((500, 570))
        photo_left, photo_top = 80 + (500 - crop.width)//2, 380 + (570 - crop.height)//2
        draw.rounded_rectangle((70, 370, 590, 960), radius=18, fill="white", outline="#d9e2e7", width=2)
        page.paste(crop, (photo_left, photo_top))
        x, y = 640, 385
        draw.text((x, y), "VISIBLE OBSERVATION", font=small_font, fill="#167d74")
        y += 46
        description = detail.get("description", "").strip() or "Selected candidate. Add only visible details you can verify in the source image."
        lines = wrapped_lines(draw, description, body_font, 510)
        for line in lines[:15]:
            draw.text((x, y), line, font=body_font, fill="#263b46")
            y += 36
        draw.text((80, 1025), "LOCATION IN SOURCE", font=small_font, fill="#167d74")
        draw.text((80, 1070), region_position(box, original.size), font=body_font, fill="#263b46")
        draw.text((80, 1120), f"Pixel bounds: {box[0]}, {box[1]} to {box[2]}, {box[3]}  |  Crop: {box[2]-box[0]} x {box[3]-box[1]} px", font=small_font, fill="#536773")
        draw.text((80, 1180), "ANALYST NOTE / RELEVANCE", font=small_font, fill="#167d74")
        relevance = detail.get("relevance", "").strip() or "No security or OSINT context entered."
        note_lines = wrapped_lines(draw, relevance, body_font, 1080)
        for index, line in enumerate(note_lines[:8]):
            draw.text((80, 1220 + index * 36), line, font=body_font, fill="#263b46")
        draw.text((80, 1585), "Source SHA-256: " + source_hash, font=small_font, fill="#536773")
        remainder = wrapped_lines(draw, " ".join(lines[15:]), body_font, 1080) if len(lines) > 15 else []
        draw.line((80, 1665, 1160, 1665), fill="#cbd7dd", width=2)
        draw.text((80, 1680), "Analyst notes require review. Object detection does not verify identity or intent.", font=small_font, fill="#536773")
        pages.append(page)
        remainder += wrapped_lines(draw, " ".join(note_lines[8:]), body_font, 1080) if len(note_lines) > 8 else []
        while remainder:
            extra = Image.new("RGB", size, "#f7f9fb")
            extra_draw = ImageDraw.Draw(extra)
            extra_draw.rectangle((0, 0, size[0], 28), fill="#167d74")
            extra_draw.text((80, 76), f"{label[:45]} | continued", font=title_font, fill="#142a35")
            y = 180
            for line in remainder[:38]:
                extra_draw.text((80, y), line, font=body_font, fill="#263b46")
                y += 36
            pages.append(extra)
            remainder = remainder[38:]

    meta_text = extract_metadata_text(source)
    meta_font = report_font(20)
    meta_title_font = report_font(44, True)
    meta_small_font = report_font(19)
    meta_lines = []
    temp_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    for raw_line in meta_text.splitlines():
        if not raw_line.strip():
            meta_lines.append("")
        else:
            meta_lines.extend(wrapped_lines(temp_draw, raw_line, meta_font, 1080))
    if not meta_lines:
        meta_lines = ["No metadata found."]

    first_meta = True
    while meta_lines:
        meta_page = Image.new("RGB", size, "#f7f9fb")
        meta_draw = ImageDraw.Draw(meta_page)
        meta_draw.rectangle((0, 0, size[0], 28), fill="#167d74")
        heading = "FrameFind | Source metadata" if first_meta else "Source metadata | continued"
        meta_draw.text((80, 76), heading, font=meta_title_font, fill="#142a35")
        if first_meta:
            meta_draw.text((80, 146), f"Source: {source.name}", font=meta_small_font, fill="#536773")
            meta_draw.text((80, 179), f"Source SHA-256: {source_hash}", font=meta_small_font, fill="#536773")
            meta_draw.line((80, 225, 1160, 225), fill="#cbd7dd", width=2)
            y_start, max_lines = 255, 42
        else:
            y_start, max_lines = 160, 46
        y = y_start
        for line in meta_lines[:max_lines]:
            if line:
                meta_draw.text((80, y), line, font=meta_font, fill="#263b46")
            y += 31
        meta_draw.line((80, 1665, 1160, 1665), fill="#cbd7dd", width=2)
        meta_draw.text((80, 1680), "Extracted locally with ffprobe.", font=meta_small_font, fill="#536773")
        pages.append(meta_page)
        meta_lines = meta_lines[max_lines:]
        first_meta = False

    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.stem + ".partial.pdf")
    try:
        pages[0].save(temp, "PDF", save_all=True, append_images=pages[1:], resolution=150)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


class ReportEditor:
    """Review selected image regions and export their crops and descriptions."""

    def __init__(self, app, source):
        self.app = app
        self.source = source
        with Image.open(source) as opened:
            rgba = ImageOps.exif_transpose(opened).convert("RGBA")
        
        self.original = Image.new("RGB", rgba.size, "white")
        self.original.paste(rgba, mask=rgba.getchannel("A"))
        self.regions = []  
        self.details = []
        self.selected = None
        self.anchor = None
        self.busy = False
        self.responses = Queue()

        win = self.window = tk.Toplevel(app.root)
        win.title("Prepare for report")
        win.geometry("1060x680")
        win.minsize(760, 480)
        win.transient(app.root)
        win.protocol("WM_DELETE_WINDOW", self.close)
        panel = ttk.Frame(win, padding=10)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="Drag to select an item. Right-click a box to remove it. Review each description before export.").pack(anchor="w")
        bar = ttk.Frame(panel)
        bar.pack(fill="x", pady=6)
        self.prompt = ttk.Entry(bar)
        self.prompt.insert(0, "ID badge")
        self.prompt.pack(side="left", expand=True, fill="x")
        self.suggest_button = ttk.Button(bar, text="Find areas with local model", command=self.suggest)
        self.suggest_button.pack(side="left", padx=5)
        self.undo_button = ttk.Button(bar, text="Undo last box", command=self.undo)
        self.undo_button.pack(side="left")
        footer = ttk.Frame(panel)
        footer.pack(side="bottom", fill="x", pady=(6, 0))
        self.export_button = ttk.Button(footer, text="Export PDF report", command=self.export_pdf)
        self.export_button.pack(side="right")
        ttk.Button(footer, text="Export redacted PNG", command=self.export).pack(side="right", padx=6)
        self.status = tk.StringVar(master=win, value="Select visual evidence for the report.")
        ttk.Label(footer, textvariable=self.status, wraplength=335).pack(side="left")
        content = ttk.Frame(panel)
        content.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(content, background="#162127", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side="left", fill="both", expand=True)
        detail_panel = ttk.Frame(content, width=280, padding=(10, 0, 0, 0))
        detail_panel.pack(side="right", fill="y")
        detail_panel.pack_propagate(False)
        ttk.Label(detail_panel, text="Selected items").pack(anchor="w")
        self.item_list = tk.Listbox(detail_panel, height=8, exportselection=False)
        self.item_list.pack(fill="x", pady=(3, 10))
        self.item_list.bind("<<ListboxSelect>>", self.select_item)
        ttk.Label(detail_panel, text="Item name / category").pack(anchor="w")
        self.label_entry = ttk.Entry(detail_panel)
        self.label_entry.pack(fill="x", pady=(3, 10))
        self.label_entry.bind("<FocusOut>", self.save_detail)
        self.label_entry.bind("<Return>", self.save_detail)
        ttk.Label(detail_panel, text="Visible details, clothing, appearance").pack(anchor="w")
        self.description = tk.Text(detail_panel, height=6, wrap="word")
        self.description.pack(fill="both", expand=True, pady=(3, 8))
        self.description.bind("<FocusOut>", self.save_detail)
        ttk.Label(detail_panel, text="Why this matters / OSINT context").pack(anchor="w")
        self.relevance = tk.Text(detail_panel, height=5, wrap="word")
        self.relevance.pack(fill="both", expand=True, pady=(3, 8))
        self.relevance.bind("<FocusOut>", self.save_detail)
        ttk.Label(detail_panel, text="Use only observations you can verify. No download is needed.", wraplength=260).pack(anchor="w")
        self.canvas.bind("<Configure>", self.resize)
        self.canvas.bind("<ButtonPress-1>", self.begin)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.finish)
        self.canvas.bind("<Button-3>", self.remove)
        self.refresh()
        win.grab_set()

    def resize(self, event):
        self.anchor = None
        preview = self.original.copy()
        preview.thumbnail((max(1, event.width), max(1, event.height)))
        self.photo = ImageTk.PhotoImage(preview, master=self.window)
        self.left = (event.width - preview.width) // 2
        self.top = (event.height - preview.height) // 2
        self.sx = preview.width / self.original.width
        self.sy = preview.height / self.original.height
        self.canvas.delete("all")
        self.canvas.create_image(self.left, self.top, anchor="nw", image=self.photo)
        self.refresh()

    def point(self, event, clamp=False):
        x = (event.x - self.left) / self.sx
        y = (event.y - self.top) / self.sy
        w, h = self.original.size
        if not clamp and not (0 <= x < w and 0 <= y < h):
            return None
        return max(0, min(x, w)), max(0, min(y, h))

    def begin(self, event):
        self.anchor = self.point(event)

    def drag(self, event):
        self.canvas.delete("draft")
        if self.anchor is not None:
            x, y = self.anchor
            u, v = self.point(event, clamp=True)
            self.canvas.create_rectangle(self.left + x*self.sx, self.top + y*self.sy,
                                         self.left + u*self.sx, self.top + v*self.sy,
                                         outline="#16edab", width=2, tags="draft")

    def finish(self, event):
        if self.anchor is None:
            return
        end = self.point(event, clamp=True)
        self.save_detail()
        self.add_box((*self.anchor, *end))
        self.anchor = None
        self.canvas.delete("draft")
        self.refresh()

    def add_box(self, box):
        x, y, u, v = box
        x, u = sorted((x, u))
        y, v = sorted((y, v))
        if x == u or y == v:
            return
        x, u = max(0, math.floor(x)), min(self.original.width, math.ceil(u))
        y, v = max(0, math.floor(y)), min(self.original.height, math.ceil(v))
        region = (x, y, u, v)
        if x < u and y < v and region not in self.regions:
            self.regions.append(region)
            self.details.append({"label": self.app.query.get().strip() or "Selected item", "description": "", "relevance": ""})
            self.selected = len(self.regions) - 1
            self.sync_details()

    def refresh(self):
        self.canvas.delete("cover")
        for index, (x, y, u, v) in enumerate(self.regions):
            self.canvas.create_rectangle(self.left + x*self.sx, self.top + y*self.sy,
                                         self.left + u*self.sx, self.top + v*self.sy,
                                         outline="#ffffff" if index == self.selected else "#16edab", width=3, tags="cover")
        enabled = "normal" if self.regions and not self.busy else "disabled"
        self.export_button.configure(state=enabled)
        self.undo_button.configure(state=enabled)
        if not self.busy:
            self.status.set(f"{len(self.regions)} area(s) marked for export.")

    def undo(self):
        if self.regions:
            self.save_detail()
            self.regions.pop()
            self.details.pop()
            self.selected = min(self.selected or 0, len(self.regions)-1) if self.regions else None
            self.sync_details()
            self.refresh()

    def remove(self, event):
        point = self.point(event)
        if point:
            x, y = point
            for index in reversed(range(len(self.regions))):
                left, top, right, bottom = self.regions[index]
                if left <= x < right and top <= y < bottom:
                    self.save_detail()
                    del self.regions[index]
                    del self.details[index]
                    self.selected = min(index, len(self.regions)-1) if self.regions else None
                    self.sync_details()
                    break
            self.refresh()

    def sync_details(self):
        self.item_list.delete(0, "end")
        for number, detail in enumerate(self.details, 1):
            self.item_list.insert("end", f"{number}. {detail['label']}")
        if self.selected is None:
            self.label_entry.delete(0, "end")
            self.description.delete("1.0", "end")
            self.relevance.delete("1.0", "end")
            return
        self.item_list.selection_set(self.selected)
        self.item_list.see(self.selected)
        self.label_entry.delete(0, "end")
        self.label_entry.insert(0, self.details[self.selected]["label"])
        self.description.delete("1.0", "end")
        self.description.insert("1.0", self.details[self.selected]["description"])
        self.relevance.delete("1.0", "end")
        self.relevance.insert("1.0", self.details[self.selected].get("relevance", ""))

    def save_detail(self, event=None):
        if self.selected is not None and self.selected < len(self.details):
            self.details[self.selected]["label"] = self.label_entry.get().strip()
            self.details[self.selected]["description"] = self.description.get("1.0", "end-1c").strip()
            self.details[self.selected]["relevance"] = self.relevance.get("1.0", "end-1c").strip()
            self.item_list.delete(self.selected)
            self.item_list.insert(self.selected, f"{self.selected+1}. {self.details[self.selected]['label']}")
            self.item_list.selection_set(self.selected)

    def select_item(self, event=None):
        selection = self.item_list.curselection()
        if not selection or selection[0] == self.selected:
            return
        self.save_detail()
        self.selected = selection[0]
        self.sync_details()
        self.refresh()

    def suggest(self):
        query = self.prompt.get().strip().strip(".").strip()
        if not query or self.busy:
            return
        self.busy = True
        self.suggest_button.configure(state="disabled")
        self.refresh()
        self.status.set("Looking for suggested areas…")
        threading.Thread(target=self.find_boxes, args=(query,), daemon=True).start()
        self.window.after(100, self.collect)

    def find_boxes(self, query):
        try:
            if self.app.detector is None:
                self.app.detector = Detector()
            self.responses.put((self.app.detector.boxes(self.original, query), None))
        except Exception as exc:
            self.responses.put(([], str(exc)))

    def collect(self):
        try:
            boxes, error = self.responses.get_nowait()
        except Empty:
            self.window.after(100, self.collect)
            return
        self.busy = False
        self.suggest_button.configure(state="normal")
        self.save_detail()
        for box in boxes:
            self.add_box(box)
        self.refresh()
        if error:
            messagebox.showerror("AI suggestions", error, parent=self.window)
        elif not boxes:
            self.status.set("No suggestions. Drag to mark an area.")

    def export(self):
        if self.busy or not self.regions:
            return
        folder = ROOT / "results"
        target = folder / ("report-redacted-" + uuid.uuid4().hex + ".png")
        
        result = self.original.copy()
        for box in self.regions:
            result.paste("black", box)
        try:
            folder.mkdir(exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False) as out:
                temp = Path(out.name)
            try:
                result.save(temp, format="PNG")
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
        except OSError as exc:
            messagebox.showerror("Export failed", str(exc), parent=self.window)
            return
        messagebox.showinfo("Exported redacted PNG", str(target), parent=self.window)

    def export_pdf(self):
        if self.busy or not self.regions:
            return
        self.save_detail()
        target = ROOT / "results" / ("report-" + uuid.uuid4().hex[:12] + ".pdf")
        regions = self.regions[:]
        details = [detail.copy() for detail in self.details]
        try:
            create_report_pdf(self.source, self.original, regions, details, target)
        except (OSError, ValueError) as exc:
            messagebox.showerror("PDF export failed", str(exc), parent=self.window)
            return
        note = "\nAdd verified observations and export again if any item is incomplete." if any(not d["description"].strip() for d in details) else ""
        messagebox.showinfo("PDF report exported", str(target) + note, parent=self.window)

    def close(self):
        if self.busy:
            self.status.set("Waiting for AI suggestions…")
        else:
            self.window.destroy()



def find_ffprobe():
    for folder in (ROOT / ".runtime" / "tools", ROOT / ".runtime"):
        for candidate in (folder / "ffprobe", folder / "ffprobe.exe"):
            if candidate.is_file():
                return str(candidate)
    return shutil.which("ffprobe")


def run_ffprobe_hidden(args, timeout=25):
    kwargs = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout,
    }
    if sys.platform == "win32":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = subprocess.SW_HIDE
        kwargs["startupinfo"] = si
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        proc = subprocess.run(args, **kwargs)
    except subprocess.TimeoutExpired:
        return False, "Timed out while extracting metadata."
    except OSError as exc:
        return False, f"Failed to run ffprobe: {exc}"
    output = (proc.stdout or "").strip()
    if proc.returncode != 0 and not output:
        err = (proc.stderr or "").strip()
        return False, err or f"ffprobe exited with code {proc.returncode}"
    return True, output


def _format_kv_lines(lines, data, skip_keys=()):
    for key, value in data.items():
        if key in skip_keys or value is None or value == "":
            continue
        if isinstance(value, dict):
            if value:
                lines.append(f"  {key}:")
                for sub_k, sub_v in value.items():
                    lines.append(f"    {sub_k}: {sub_v}")
        else:
            lines.append(f"  {key}: {value}")


def extract_metadata_text(source):
    ffprobe_exe = find_ffprobe()
    if not ffprobe_exe:
        return "ffprobe not found in PATH or .runtime/tools."

    ok, out = run_ffprobe_hidden([
        ffprobe_exe, "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", "-show_chapters", str(source)
    ])
    if not ok:
        return out

    try:
        parsed = json.loads(out)
    except (ValueError, TypeError):
        return out

    lines = []
    fmt = parsed.get("format")
    if fmt:
        lines.append("=== Format & Container Metadata ===")
        _format_kv_lines(lines, fmt, skip_keys=("tags", "filename"))
        tags = fmt.get("tags") or {}
        if tags:
            lines.append("  Hidden / Container Tags:")
            for k, v in tags.items():
                lines.append(f"    {k}: {v}")
        lines.append("")

    for idx, stream in enumerate(parsed.get("streams") or []):
        codec_type = stream.get("codec_type", "unknown")
        lines.append(f"=== Stream #{idx} ({codec_type}) ===")
        _format_kv_lines(lines, stream, skip_keys=("tags", "disposition", "side_data_list"))
        tags = stream.get("tags") or {}
        if tags:
            lines.append("  Stream Tags:")
            for k, v in tags.items():
                lines.append(f"    {k}: {v}")
        lines.append("")

    chapters = parsed.get("chapters") or []
    if chapters:
        lines.append(f"=== Chapters ({len(chapters)}) ===")
        for idx, ch in enumerate(chapters):
            lines.append(f"  Chapter #{idx}: {ch.get('start_time', '?')} -> {ch.get('end_time', '?')}")
            for k, v in (ch.get("tags") or {}).items():
                lines.append(f"    {k}: {v}")
        lines.append("")

    return "\n".join(lines).strip() or "No metadata found."


class MetadataViewer:
    def __init__(self, app, source):
        self.app = app
        self.source = source
        self.text_result = ""
        self.win = tk.Toplevel(app.root)
        self.win.title(f"Metadata — {source.name}")
        self.win.geometry("780x560")
        self.win.minsize(520, 380)

        panel = ttk.Frame(self.win, padding=14)
        panel.pack(fill="both", expand=True)

        size_kb = source.stat().st_size / 1024
        self.header_var = tk.StringVar(
            value=f"File: {source.name}  ({size_kb:.1f} KB)  |  Extracting metadata..."
        )
        ttk.Label(panel, textvariable=self.header_var, wraplength=740).pack(anchor="w", pady=(0, 8))

        text_frame = ttk.Frame(panel)
        text_frame.pack(fill="both", expand=True)
        self.txt = tk.Text(text_frame, wrap="word", font=("Consolas", 10), bg="#ffffff", fg="#000000")
        yscroll = ttk.Scrollbar(text_frame, orient="vertical", command=self.txt.yview)
        self.txt.configure(yscrollcommand=yscroll.set)
        yscroll.pack(side="right", fill="y")
        self.txt.pack(side="left", fill="both", expand=True)
        self.txt.insert("1.0", "Extracting metadata with ffprobe...")
        self.txt.configure(state="disabled")

        bar = ttk.Frame(panel)
        bar.pack(fill="x", pady=(10, 0))
        ttk.Button(bar, text="Copy text", command=self.copy_text).pack(side="left")
        self.export_btn = ttk.Button(bar, text="Export TXT", state="disabled", command=self.export_txt)
        self.export_btn.pack(side="left", padx=(8, 0))
        ttk.Button(bar, text="Close", command=self.win.destroy).pack(side="right")

        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        sha = file_sha256(self.source)
        meta_text = extract_metadata_text(self.source)
        if self.win.winfo_exists():
            self.win.after(0, lambda: self._populate(sha, meta_text))

    def _populate(self, sha, meta_text):
        if not self.win.winfo_exists():
            return
        size_kb = self.source.stat().st_size / 1024
        header = f"File: {self.source.name}  ({size_kb:.1f} KB)  |  SHA-256: {sha}"
        self.header_var.set(f"File: {self.source.name}  ({size_kb:.1f} KB)  |  SHA-256: {sha[:16]}...")
        self.text_result = f"{header}\n\n{meta_text}\n"
        self.txt.configure(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.insert("1.0", meta_text)
        self.txt.configure(state="disabled")
        self.export_btn.configure(state="normal")

    def copy_text(self):
        content = self.txt.get("1.0", "end-1c")
        self.win.clipboard_clear()
        self.win.clipboard_append(content)

    def export_txt(self):
        output_dir = ROOT / "results"
        output_dir.mkdir(exist_ok=True, parents=True)
        target = output_dir / f"{self.source.stem[:60]}-metadata-{uuid.uuid4().hex[:8]}.txt"
        target.write_text(self.text_result, encoding="utf-8")
        messagebox.showinfo("Metadata exported", f"Saved to:\n{target}", parent=self.win)


class App:
    def __init__(self, root):
        self.root = root
        root.title("FrameFind")
        root.geometry("900x675")
        root.minsize(620, 470)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.events = Queue()
        self.source = self.result = self.detector = self.photo = None
        self.busy = False
        self.query = tk.StringVar(value="person")
        self.filename = tk.StringVar(value="Choose an image or a video")
        self.status = tk.StringVar(value="Ready")
        panel = ttk.Frame(root, padding=18)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="FrameFind", font=("Segoe UI", 24, "bold")).pack(anchor="w")
        row = ttk.Frame(panel)
        row.pack(fill="x", pady=(10, 7))
        self.choose = ttk.Button(row, text="Open media…", command=self.pick)
        self.choose.pack(side="left")
        ttk.Label(row, textvariable=self.filename).pack(side="left", padx=10)
        ttk.Label(panel, text="Choose a category or describe an object in English").pack(anchor="w")
        row = ttk.Frame(panel)
        row.pack(fill="x", pady=(3, 10))
        self.search = ttk.Combobox(row, values=PRESETS, textvariable=self.query)
        self.search.pack(side="left", expand=True, fill="x")
        self.search.bind("<Return>", lambda _: self.start())
        self.run = ttk.Button(row, text="Detect", command=self.start)
        self.run.pack(side="left", padx=(8, 0))
        self.report_button = ttk.Button(row, text="Prepare for report", command=self.prepare_report)
        self.report_button.pack(side="left", padx=(8, 0))
        self.meta_button = ttk.Button(row, text="Metadata", command=self.show_metadata)
        self.meta_button.pack(side="left", padx=(8, 0))
        footer = ttk.Frame(panel)
        footer.pack(side="bottom", fill="x", pady=(8, 0))
        ttk.Label(footer, textvariable=self.status, wraplength=440).pack(side="left")
        self.open_btn = ttk.Button(footer, text="Open saved result", state="disabled", command=self.open_result)
        self.open_btn.pack(side="right")
        self.canvas = tk.Canvas(panel, background="#162127", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.preview = None
        self.canvas.bind("<Configure>", lambda _: self.redraw())
        self.root.after(100, self.poll)

    def redraw(self):
        self.canvas.delete("all")
        w, h = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        if self.preview is None:
            self.canvas.create_text(w/2, h/2, text="Media preview", fill="#bac8ce", font=("Segoe UI", 16))
        else:
            image = self.preview.copy()
            image.thumbnail((w, h))
            self.photo = ImageTk.PhotoImage(image)
            self.canvas.create_image(w/2, h/2, image=self.photo)

    def pick(self):
        file = filedialog.askopenfilename(filetypes=[
            ("Images and videos", " ".join("*" + ext for ext in sorted(IMAGES | VIDEOS)))])
        if not file:
            return
        self.source = Path(file)
        self.filename.set(self.source.name)
        self.result = self.preview = None
        self.open_btn.configure(state="disabled")
        self.status.set("Ready")
        if self.source.suffix.lower() in IMAGES:
            try:
                with Image.open(file) as image:
                    self.preview = ImageOps.exif_transpose(image).convert("RGB")
                    self.preview.thumbnail((1000, 700))
            except OSError as exc:
                self.source = None
                self.status.set("Choose another image.")
                messagebox.showerror("Could not open image", str(exc))
        self.redraw()

    def start(self):
        if self.busy:
            return
        query = self.query.get().strip()
        if not self.source or not query.strip(". "):
            messagebox.showinfo("FrameFind", "Choose a file and enter a search first.")
            return
        self.busy = True
        self.result = None
        for widget in (self.run, self.choose, self.search, self.report_button, self.open_btn):
            widget.configure(state="disabled")
        self.status.set("Loading local model…" if self.detector is None else "Searching…")
        threading.Thread(target=self.worker, args=(self.source, query), daemon=True).start()

    def worker(self, source, query):
        try:
            if self.detector is None:
                self.detector = Detector()
            def report(msg):
                self.events.put(("progress", msg))
            report("Searching…")
            self.events.put(("done", process(source, query, self.detector, report)))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def poll(self):
        try:
            while True:
                kind, content = self.events.get_nowait()
                if kind == "progress":
                    self.status.set(content)
                    continue
                self.busy = False
                for widget in (self.run, self.choose, self.search, self.report_button):
                    widget.configure(state="normal")
                if kind == "done":
                    self.result, self.preview, status = content
                    self.redraw()
                    self.status.set(status + " Saved in results.")
                    self.open_btn.configure(state="normal")
                else:
                    self.status.set("Processing failed.")
                    messagebox.showerror("FrameFind", content)
        except Empty:
            pass
        self.root.after(100, self.poll)

    def prepare_report(self):
        if self.busy:
            return
        if self.source is None or self.source.suffix.lower() not in IMAGES:
            messagebox.showinfo("Prepare for report", "Choose a still image with Open media first.")
            return
        try:
            ReportEditor(self, self.source)
        except OSError as exc:
            messagebox.showerror("Could not open image", str(exc))

    def show_metadata(self):
        if self.source is None:
            messagebox.showinfo("Metadata", "Choose an image or video with Open media first.")
            return
        MetadataViewer(self, self.source)

    def open_result(self):
        try:
            os.startfile(str(self.result))
        except OSError as exc:
            messagebox.showerror("Open result", str(exc))

    def close(self):
        if self.busy:
            messagebox.showinfo("Processing", "Please wait until the current file finishes.")
        else:
            self.root.destroy()


if __name__ == "__main__":
    if "--check" in sys.argv:
        Detector().boxes(Image.new("RGB", (160, 160)), "person")
        print("Offline model check passed.")
    else:
        root = tk.Tk()
        App(root)
        root.mainloop()
