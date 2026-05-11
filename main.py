import threading
from pathlib import Path
import tkinter as tk
from tkinter import Tk, filedialog, ttk, StringVar, BooleanVar

from PIL import Image

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}

MODELS = [
    "chroma:auto",
    "chroma:green",
    "chroma:blue",
    "hf:BiRefNet_HR",
    "hf:BiRefNet",
    "hf:BiRefNet-portrait",
    "hf:RMBG-2.0",
    "rembg:birefnet-massive",
    "rembg:birefnet-general",
    "rembg:birefnet-general-lite",
    "rembg:birefnet-portrait",
    "rembg:birefnet-dis",
    "rembg:birefnet-hrsod",
    "rembg:birefnet-cod",
    "rembg:isnet-general-use",
    "rembg:isnet-anime",
    "rembg:u2net",
    "rembg:u2netp",
    "rembg:u2net_human_seg",
    "rembg:u2net_cloth_seg",
    "rembg:sam",
]

MODEL_HINT = {
    "chroma:auto": "★単色背景に最適 色キーで抜く・縁の色被り除去あり",
    "chroma:green": "緑背景を抜く（グリーンスクリーン）",
    "chroma:blue": "青背景を抜く（ブルースクリーン）",
    "hf:BiRefNet_HR": "★最高精度 PyTorch FP16/MPS, 2048解像度",
    "hf:BiRefNet": "PyTorch版BiRefNet, 1024解像度",
    "hf:BiRefNet-portrait": "PyTorch版・人物特化",
    "hf:RMBG-2.0": "BRIA社のBiRefNet派生・商用要ライセンス",
    "rembg:birefnet-massive": "rembg(ONNX量子化)・速いが精度はHFより落ちる",
    "rembg:birefnet-general": "rembg汎用",
    "rembg:birefnet-general-lite": "rembg軽量",
    "rembg:birefnet-portrait": "rembg人物",
    "rembg:birefnet-dis": "rembg細構造",
    "rembg:birefnet-hrsod": "rembg高解像度",
    "rembg:birefnet-cod": "rembgカモフラ",
    "rembg:isnet-general-use": "rembg従来型",
    "rembg:isnet-anime": "rembgアニメ",
    "rembg:u2net": "rembg標準",
    "rembg:u2netp": "rembg軽量",
    "rembg:u2net_human_seg": "rembg人物",
    "rembg:u2net_cloth_seg": "rembg衣服",
    "rembg:sam": "rembg SAM",
}


class Backend:
    def __init__(self, model_name: str, alpha_matting: bool, post_process: bool):
        self.kind, _, self.sub = model_name.partition(":")
        self.alpha_matting = alpha_matting
        self.post_process = post_process
        self.session = None
        self.hf_model = None

    def load(self):
        if self.kind == "hf":
            from birefnet_hf import BiRefNetHF
            self.hf_model = BiRefNetHF(self.sub)
            return f"HF/{self.sub} on {self.hf_model.device} dtype={self.hf_model.dtype}"
        elif self.kind == "chroma":
            return f"chroma-key/{self.sub}"
        else:
            from rembg import new_session
            self.session = new_session(self.sub)
            return f"rembg/{self.sub}"

    def remove(self, img: Image.Image) -> Image.Image:
        if self.kind == "hf":
            return self.hf_model.remove(img)
        if self.kind == "chroma":
            from chroma_key import chroma_key
            color = None
            if self.sub == "green":
                color = (0, 200, 0)
            elif self.sub == "blue":
                color = (0, 0, 200)
            return chroma_key(img, key_color=color)
        from rembg import remove as rembg_remove
        rgba = img.convert("RGBA") if img.mode != "RGBA" else img
        return rembg_remove(
            rgba,
            session=self.session,
            alpha_matting=self.alpha_matting,
            post_process_mask=self.post_process,
        )


class App:
    def __init__(self, root: Tk):
        self.root = root
        root.title("Batch Background Remover")
        root.geometry("760x600")

        self.input_dir = StringVar()
        self.output_dir = StringVar()
        self.model = StringVar(value="hf:BiRefNet_HR")
        self.recursive = BooleanVar(value=False)
        self.alpha_matting = BooleanVar(value=False)
        self.post_process = BooleanVar(value=True)
        self.processing = False
        self.cancel_flag = False

        pad = {"padx": 8, "pady": 4}

        f1 = ttk.Frame(root)
        f1.pack(fill="x", **pad)
        ttk.Label(f1, text="入力フォルダ", width=12).pack(side="left")
        ttk.Entry(f1, textvariable=self.input_dir).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(f1, text="選択", command=self.choose_input).pack(side="left")

        f2 = ttk.Frame(root)
        f2.pack(fill="x", **pad)
        ttk.Label(f2, text="出力フォルダ", width=12).pack(side="left")
        ttk.Entry(f2, textvariable=self.output_dir).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(f2, text="選択", command=self.choose_output).pack(side="left")

        f3 = ttk.Frame(root)
        f3.pack(fill="x", **pad)
        ttk.Label(f3, text="モデル", width=12).pack(side="left")
        cb = ttk.Combobox(f3, textvariable=self.model, values=MODELS, state="readonly", width=32)
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", self.on_model_changed)
        self.hint_label = ttk.Label(f3, text=MODEL_HINT[self.model.get()], foreground="#666")
        self.hint_label.pack(side="left", padx=8)

        f4 = ttk.Frame(root)
        f4.pack(fill="x", **pad)
        ttk.Checkbutton(f4, text="サブフォルダも処理", variable=self.recursive).pack(side="left", padx=4)
        ttk.Checkbutton(f4, text="アルファマット（rembg時のみ・低速）", variable=self.alpha_matting).pack(side="left", padx=4)
        ttk.Checkbutton(f4, text="後処理（rembg時のみ）", variable=self.post_process).pack(side="left", padx=4)

        f5 = ttk.Frame(root)
        f5.pack(fill="x", **pad)
        self.start_btn = ttk.Button(f5, text="開始", command=self.start)
        self.start_btn.pack(side="left", padx=4)
        self.cancel_btn = ttk.Button(f5, text="キャンセル", command=self.cancel, state="disabled")
        self.cancel_btn.pack(side="left", padx=4)

        self.progress = ttk.Progressbar(root, mode="determinate")
        self.progress.pack(fill="x", padx=10, pady=4)

        self.status = StringVar(value="準備完了")
        ttk.Label(root, textvariable=self.status).pack(anchor="w", padx=10)

        log_frame = ttk.Frame(root)
        log_frame.pack(fill="both", expand=True, padx=10, pady=8)
        self.log_text = tk.Text(log_frame, height=16, wrap="none")
        self.log_text.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        sb.pack(side="right", fill="y")
        self.log_text.config(yscrollcommand=sb.set)

    def on_model_changed(self, _evt=None):
        self.hint_label.config(text=MODEL_HINT.get(self.model.get(), ""))

    def log(self, msg: str):
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")

    def choose_input(self):
        d = filedialog.askdirectory(title="入力フォルダを選択")
        if d:
            self.input_dir.set(d)
            if not self.output_dir.get():
                self.output_dir.set(str(Path(d) / "_transparent"))

    def choose_output(self):
        d = filedialog.askdirectory(title="出力フォルダを選択")
        if d:
            self.output_dir.set(d)

    def cancel(self):
        self.cancel_flag = True
        self.status.set("キャンセル要求中...")

    def collect_files(self, root_dir: Path) -> list[Path]:
        it = root_dir.rglob("*") if self.recursive.get() else root_dir.iterdir()
        return sorted(p for p in it if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS)

    def start(self):
        if self.processing:
            return
        inp = self.input_dir.get().strip()
        out = self.output_dir.get().strip()
        if not inp or not out:
            self.log("入力／出力フォルダを指定してください")
            return
        if not Path(inp).is_dir():
            self.log(f"入力フォルダが存在しません: {inp}")
            return

        self.processing = True
        self.cancel_flag = False
        self.start_btn.config(state="disabled")
        self.cancel_btn.config(state="normal")
        threading.Thread(target=self.process, args=(inp, out, self.model.get()), daemon=True).start()

    def process(self, inp: str, out: str, model_name: str):
        try:
            in_root = Path(inp)
            out_root = Path(out)
            out_root.mkdir(parents=True, exist_ok=True)

            files = self.collect_files(in_root)
            if not files:
                self.log("画像ファイルが見つかりません")
                return

            self.status.set(f"モデル読み込み中: {model_name}")
            self.log(f"モデル: {model_name} / 対象: {len(files)} 件")
            backend = Backend(model_name, self.alpha_matting.get(), self.post_process.get())
            info = backend.load()
            self.log(f"準備完了: {info}")

            self.progress["maximum"] = len(files)
            self.progress["value"] = 0

            ok, ng = 0, 0
            for i, f in enumerate(files, 1):
                if self.cancel_flag:
                    self.log("キャンセルされました")
                    break
                self.status.set(f"処理中 {i}/{len(files)}: {f.name}")
                try:
                    rel = f.relative_to(in_root)
                    out_path = (out_root / rel).with_suffix(".png")
                    out_path.parent.mkdir(parents=True, exist_ok=True)

                    with Image.open(f) as img:
                        result = backend.remove(img)
                        result.save(out_path)
                    ok += 1
                    self.log(f"✓ {rel} → {out_path.name}")
                except Exception as e:
                    ng += 1
                    self.log(f"✗ {f.name}: {e}")
                self.progress["value"] = i

            self.status.set(f"完了: 成功 {ok} / 失敗 {ng}")
            self.log(f"=== 完了: 成功 {ok}, 失敗 {ng} ===")
        except Exception as e:
            self.log(f"エラー: {e}")
            self.status.set("エラーで停止")
        finally:
            self.processing = False
            self.cancel_flag = False
            self.start_btn.config(state="normal")
            self.cancel_btn.config(state="disabled")


def main():
    root = Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
