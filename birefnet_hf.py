import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

HF_MODELS = {
    "BiRefNet_HR": ("ZhengPeng7/BiRefNet_HR", (2048, 2048)),
    "BiRefNet": ("ZhengPeng7/BiRefNet", (1024, 1024)),
    "BiRefNet-portrait": ("ZhengPeng7/BiRefNet-portrait", (1024, 1024)),
    "RMBG-2.0": ("briaai/RMBG-2.0", (1024, 1024)),
}

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class BiRefNetHF:
    def __init__(self, model_key: str, device: str | None = None, half: bool = True):
        if model_key not in HF_MODELS:
            raise ValueError(f"Unknown HF model: {model_key}")
        repo, size = HF_MODELS[model_key]
        self.device = device or pick_device()
        self.input_size = size

        torch.set_float32_matmul_precision("high")
        self.model = AutoModelForImageSegmentation.from_pretrained(repo, trust_remote_code=True)
        self.model.to(self.device).eval()

        self.dtype = torch.float32
        if half and self.device != "cpu":
            try:
                self.model = self.model.half()
                self.dtype = torch.float16
            except Exception:
                self.dtype = torch.float32

        self.transform = transforms.Compose([
            transforms.Resize(size),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])

    @torch.inference_mode()
    def remove(self, image: Image.Image) -> Image.Image:
        rgb = image.convert("RGB")
        orig_size = rgb.size  # (W, H)
        x = self.transform(rgb).unsqueeze(0).to(self.device, dtype=self.dtype)

        out = self.model(x)
        if isinstance(out, (list, tuple)):
            logits = out[-1]
        elif hasattr(out, "logits"):
            logits = out.logits
        elif hasattr(out, "last_hidden_state"):
            logits = out.last_hidden_state
        else:
            logits = out

        if isinstance(logits, (list, tuple)):
            logits = logits[-1]
        mask = logits.sigmoid()[0].squeeze().float().cpu()

        mask_pil = transforms.functional.to_pil_image(mask).resize(orig_size, Image.BILINEAR)
        result = rgb.convert("RGBA")
        result.putalpha(mask_pil)
        return result
