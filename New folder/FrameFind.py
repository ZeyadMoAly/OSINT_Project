"""FrameFind — افتح START للتشغيل. للشرح ابدأ بدالة boxes ثم mark ثم process."""
from contextlib import ExitStack
from pathlib import Path
from queue import Empty, Queue
import os
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import uuid

from PIL import Image, ImageDraw, ImageOps, ImageTk

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / ".runtime" / "model"
VIDEOS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


PRESETS = ("person", "car", "bicycle", "backpack", "bus", "cat", "dog",
           "bottle", "chair", "laptop", "keyboard", "cell phone")


# 1. البحث بالنص داخل صورة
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
        # بنبعت الصورة والوصف مع بعض للموديل.
        prompt = query.strip().lower().rstrip(".") + "."
        inputs = self.processor(images=image, text=prompt, return_tensors="pt")
        with self.torch.inference_mode():
            output = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            output, inputs.input_ids, box_threshold=0.35, text_threshold=0.25,
            target_sizes=[(image.height, image.width)]
        )[0]
        # كل مربع عبارة عن إحداثيات الركن العلوي الشمال والسفلي اليمين.
        return result["boxes"].tolist()


# 2. رسم المربعات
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


# 3. معالجة الملف وحفظ نسخة بالنتيجة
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


# معالجة الفيديو بتكرر نفس البحث على كل فريم مختار.
def video_frames(pipe):
    # FFmpeg's PPM muxer writes this header before each packed RGB frame.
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


# واجهة اختيار الملف والوصف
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
        for widget in (self.run, self.choose, self.search, self.open_btn):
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
                for widget in (self.run, self.choose, self.search):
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


def prepare():
    from huggingface_hub import snapshot_download
    snapshot_download(
        "IDEA-Research/grounding-dino-tiny",
        revision="a2bb814dd30d776dcf7e30523b00659f4f141c71",
        local_dir=MODEL,
        allow_patterns=["*.json", "vocab.txt", "model.safetensors", "README.md"],
    )


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        prepare()
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        if "--check" in sys.argv:
            Detector().boxes(Image.new("RGB", (160, 160)), "person")
            print("Offline model check passed.")
        else:
            root = tk.Tk()
            App(root)
            root.mainloop()
