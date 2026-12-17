"""
Demo 3 (Streamlit): Phát Hiện Thiên Kiến Mô Hình & Kiểm Chứng Bản Đồ Nhiệt Tương Tác
Chuyển thể từ Demo 3A & 3B trong meaningful_perturbation_demos.ipynb
(Fong & Vedaldi, ICCV 2017 — Interpretable Explanations of Black Boxes by Meaningful Perturbation).

Chạy local/LAN:
    streamlit run demo3_streamlit.py
Hoặc bấm đúp run_demo3_local.bat / run_demo3_public.bat.
"""

import hashlib
import inspect
import io
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models, transforms

try:
    from streamlit_cropper import st_cropper

    HAS_CROPPER = True
except ImportError:
    st_cropper = None
    HAS_CROPPER = False


# ==============================================================================
# Configuration & Constants
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"
MODEL_SIZE = 224
CROPPER_SIZE = 280
DISPLAY_SIZE = 448  # High-res preview for perturbed image & expander

PAPER_IMAGE_FILES = {
    "tench": ("tench (Cá tench — Demo thiên kiến Slide 42)", BASE_DIR / "demo_images/tench.jpg"),
    "flute": ("flute (Sáo)", BASE_DIR / "demo_images/flute.png"),
    "sign": ("sign (Biển báo giao thông)", BASE_DIR / "demo_images/sign.jpg"),
    "dog": ("dog (Chó Samoyed)", BASE_DIR / "demo_images/samoyed.jpg"),
    "espresso": ("espresso (Tách cà phê)", BASE_DIR / "demo_images/espresso.jpg"),
    "pickup": ("pickup (Xe bán tải)", BASE_DIR / "demo_images/pickup.png"),
    "chocolate_sauce": ("chocolate_sauce (Sốt sô-cô-la)", BASE_DIR / "demo_images/chocolate_sauce.jpg"),
    "trombone": ("trombone (Kèn trombone — Slide 43)", BASE_DIR / "demo_images/trombone.png"),
}

# Demo 3A presets on 'tench' (x1, y1, x2, y2) in 224x224 coordinates (khớp Cell 11 notebook)
TENCH_PRESETS = {
    "Khung A: Người / Tay cầm (Thiên kiến)": (66, 34, 162, 130),
    "Khung B: Con cá (Vật thể chính)": (66, 136, 162, 188),
}


# ==============================================================================
# Safe Device Selection & Model Loading
# ==============================================================================
def select_safe_device() -> tuple[torch.device, str]:
    """Select CUDA only when supported natively by the installed PyTorch build; otherwise CPU."""
    override = os.environ.get("DEMO3_DEVICE", "").strip().lower()
    if override == "cpu":
        return torch.device("cpu"), "CPU (DEMO3_DEVICE=cpu)"
    if override == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda"), f"CUDA ({torch.cuda.get_device_name(0)})"
        return torch.device("cpu"), "CPU (CUDA không khả dụng)"

    if not torch.cuda.is_available():
        return torch.device("cpu"), "CPU"

    try:
        major, minor = torch.cuda.get_device_capability(0)
        arch = f"sm_{major}{minor}"
        supported_arches = set(torch.cuda.get_arch_list())
        if arch not in supported_arches:
            return (
                torch.device("cpu"),
                f"CPU (tự động fallback do GPU {arch} chưa khớp bản cu118)",
            )
        # Smoke test actual conv2d kernel before committing to CUDA
        probe = torch.zeros((1, 3, 8, 8), device="cuda")
        weight = torch.zeros((3, 3, 3, 3), device="cuda")
        _ = F.conv2d(probe, weight, padding=1)
        return torch.device("cuda"), f"CUDA ({torch.cuda.get_device_name(0)})"
    except Exception:
        return torch.device("cpu"), "CPU (tự động fallback do lỗi khởi tạo CUDA)"


@st.cache_resource(show_spinner="Đang tải GoogLeNet (ImageNet-1K)...")
def load_googlenet():
    device, device_label = select_safe_device()
    weights = models.GoogLeNet_Weights.IMAGENET1K_V1
    model = models.googlenet(weights=weights).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    labels = weights.meta["categories"]
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return model, device, device_label, labels, mean, std


# ==============================================================================
# Core Mathematical Operators (Identical to Notebook Demo 3)
# ==============================================================================
def normalize_img(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean) / std


def pil_to_tensor(img: Image.Image, device: torch.device, size: int = MODEL_SIZE) -> torch.Tensor:
    preprocess = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ])
    return preprocess(img.convert("RGB")).unsqueeze(0).to(device)


def tensor_to_np(x: torch.Tensor) -> np.ndarray:
    if x.dim() == 4:
        x = x[0]
    return x.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()


def topk_from_probs(probs: torch.Tensor, labels: list[str], k: int = 5):
    top_probs, top_idxs = torch.topk(probs, k)
    return [
        (int(idx), labels[int(idx)], float(prob))
        for idx, prob in zip(top_idxs, top_probs)
    ]


@torch.no_grad()
def predict_topk(x: torch.Tensor, k: int = 5):
    model, _, _, labels, mean, std = load_googlenet()
    logits = model(normalize_img(x, mean, std))
    probs = F.softmax(logits, dim=1)[0]
    return topk_from_probs(probs, labels, k=k)


def gaussian_blur_normalized(x: torch.Tensor, sigma: float = 10.0) -> torch.Tensor:
    if sigma <= 1e-6:
        return x.clone()

    radius = int(np.ceil(3.0 * sigma))
    coords = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    kernel_1d = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    kernel_1d = kernel_1d / kernel_1d.sum()

    C = x.shape[1]
    k_h = kernel_1d.view(1, 1, -1, 1).expand(C, 1, -1, 1)
    k_w = kernel_1d.view(1, 1, 1, -1).expand(C, 1, 1, -1)

    ones = torch.ones((1, 1, x.shape[2], x.shape[3]), dtype=x.dtype, device=x.device)
    k_h_1 = kernel_1d.view(1, 1, -1, 1)
    k_w_1 = kernel_1d.view(1, 1, 1, -1)

    num = F.conv2d(x, k_h, padding=(radius, 0), groups=C)
    num = F.conv2d(num, k_w, padding=(0, radius), groups=C)

    den = F.conv2d(ones, k_h_1, padding=(radius, 0))
    den = F.conv2d(den, k_w_1, padding=(0, radius))
    return num / (den + 1e-8)


class MultiScaleBlurBank:
    def __init__(self, x0: torch.Tensor, sigma_max: float = 10.0, num_scales: int = 8):
        self.S = num_scales
        sigmas = np.linspace(0.0, sigma_max, num_scales + 1)
        imgs = torch.cat([gaussian_blur_normalized(x0, float(s)) for s in sigmas], dim=0)
        self.bank_c = imgs.unsqueeze(0).permute(0, 2, 1, 3, 4).contiguous()

    def apply(self, mask: torch.Tensor) -> torch.Tensor:
        s_coord = (1.0 - mask) * self.S
        with torch.no_grad():
            s_low = torch.floor(s_coord.clamp(0.0, float(self.S))).long().clamp(0, self.S - 1)
            s_high = s_low + 1
        alpha = s_coord - s_low.float()

        C = self.bank_c.shape[1]
        idx_low = s_low.expand(-1, C, -1, -1).unsqueeze(2)
        idx_high = s_high.expand(-1, C, -1, -1).unsqueeze(2)
        I_low = torch.gather(self.bank_c, dim=2, index=idx_low).squeeze(2)
        I_high = torch.gather(self.bank_c, dim=2, index=idx_high).squeeze(2)
        return (1.0 - alpha) * I_low + alpha * I_high


def apply_perturbation(
    x0: torch.Tensor,
    mask: torch.Tensor,
    mean: torch.Tensor,
    mode: str = "blur",
    x_blur: torch.Tensor = None,
    blur_bank: MultiScaleBlurBank = None,
    noise_std: float = 0.25,
) -> torch.Tensor:
    if mode == "constant":
        return mask * x0 + (1.0 - mask) * mean
    elif mode == "noise":
        noise = (mean + torch.randn_like(x0) * noise_std).clamp(0.0, 1.0)
        return mask * x0 + (1.0 - mask) * noise
    elif mode == "blur":
        if x_blur is None:
            x_blur = gaussian_blur_normalized(x0, sigma=10.0)
        return mask * x0 + (1.0 - mask) * x_blur
    elif mode == "multiscale_blur":
        if blur_bank is None:
            blur_bank = MultiScaleBlurBank(x0, sigma_max=10.0, num_scales=8)
        return blur_bank.apply(mask)
    else:
        raise ValueError(f"Unknown perturbation mode: {mode}")


def tv_norm(mask: torch.Tensor, beta: float = 3.0, eps: float = 1e-8) -> torch.Tensor:
    dx = mask[:, :, 1:, :-1] - mask[:, :, :-1, :-1]
    dy = mask[:, :, :-1, 1:] - mask[:, :, :-1, :-1]
    return torch.sum((dx ** 2 + dy ** 2 + eps ** 2) ** (beta / 2.0))


def spatial_jitter(tensors, max_jitter: int = 4):
    if max_jitter <= 1:
        return tensors
    dy = int(torch.randint(0, max_jitter, (1,)).item())
    dx = int(torch.randint(0, max_jitter, (1,)).item())
    out = []
    for t in tensors:
        H, W = t.shape[-2], t.shape[-1]
        t_pad = F.pad(t, (0, max_jitter, 0, max_jitter), mode="replicate")
        out.append(t_pad[..., dy : dy + H, dx : dx + W])
    return out


@torch.no_grad()
def init_circular_mask(
    x0: torch.Tensor,
    target_class: int,
    mask_h: int,
    mask_w: int,
    perturbation: str,
    x_blur: torch.Tensor = None,
    blur_bank: MultiScaleBlurBank = None,
    use_low_res: bool = True,
    smooth_upsampled_sigma: float = 5.0,
    num_radii: int = 16,
) -> torch.Tensor:
    model, _, _, _, mean, std = load_googlenet()
    _, _, H, W = x0.shape
    p_orig = float(F.softmax(model(normalize_img(x0, mean, std)), dim=1)[0, target_class].item())
    zero_full = torch.zeros((1, 1, H, W), device=x0.device)
    x_full_pert = apply_perturbation(
        x0, zero_full, mean=mean, mode=perturbation, x_blur=x_blur, blur_bank=blur_bank
    )
    p_full = float(F.softmax(model(normalize_img(x_full_pert, mean, std)), dim=1)[0, target_class].item())
    p_thresh = p_full + 0.01 * max(p_orig - p_full, 0.0)

    ys = torch.linspace(-1.0, 1.0, mask_h, device=x0.device)
    xs = torch.linspace(-1.0, 1.0, mask_w, device=x0.device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    dist = torch.sqrt(xx ** 2 + yy ** 2)

    best_M = None
    best_p = float("inf")
    for r in np.linspace(0.15, 1.45, num_radii):
        M_cand = (dist >= float(r)).float().view(1, 1, mask_h, mask_w)
        if use_low_res:
            m_full = F.interpolate(M_cand, size=(H, W), mode="bilinear", align_corners=False)
            if smooth_upsampled_sigma > 0:
                m_full = gaussian_blur_normalized(m_full, sigma=smooth_upsampled_sigma)
        else:
            m_full = M_cand
        x_p = apply_perturbation(
            x0, m_full, mean=mean, mode=perturbation, x_blur=x_blur, blur_bank=blur_bank
        )
        p_cand = float(F.softmax(model(normalize_img(x_p, mean, std)), dim=1)[0, target_class].item())
        if p_cand < best_p:
            best_p = p_cand
            best_M = M_cand.clone()
        if p_cand <= p_thresh:
            return M_cand.clone()

    return best_M if best_M is not None else torch.full((1, 1, mask_h, mask_w), 0.5, device=x0.device)


def optimize_meaningful_perturbation(
    x0: torch.Tensor,
    target_class: int,
    num_iters: int = 250,
    lr: float = 0.1,
    l1_coeff: float = 1e-4,
    tv_coeff: float = 1e-2,
    tv_beta: float = 3.0,
    sigma_blur: float = 10.0,
    low_res_size: int = 28,
    smooth_upsampled_sigma: float = 5.0,
    max_jitter: int = 4,
    seed: int = 42,
) -> np.ndarray:
    model, _, _, _, mean, std = load_googlenet()
    torch.manual_seed(seed)
    _, _, H, W = x0.shape
    blur_bank = MultiScaleBlurBank(x0, sigma_max=sigma_blur, num_scales=8)
    M_init = init_circular_mask(
        x0,
        target_class,
        low_res_size,
        low_res_size,
        perturbation="multiscale_blur",
        blur_bank=blur_bank,
        use_low_res=True,
        smooth_upsampled_sigma=smooth_upsampled_sigma,
    )
    M = M_init.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([M], lr=lr, betas=(0.9, 0.999))
    area_scale = float(low_res_size * low_res_size)

    for _ in range(num_iters):
        optimizer.zero_grad()
        m_full = F.interpolate(M, size=(H, W), mode="bilinear", align_corners=False)
        if smooth_upsampled_sigma > 0:
            m_full = gaussian_blur_normalized(m_full, sigma=smooth_upsampled_sigma)
        x_pert = apply_perturbation(x0, m_full, mean=mean, mode="multiscale_blur", blur_bank=blur_bank)
        (x_pert,) = spatial_jitter([x_pert], max_jitter=max_jitter)

        logits = model(normalize_img(x_pert, mean, std))
        score = F.softmax(logits, dim=1)[0, target_class]
        l1_term = torch.mean(torch.abs(1.0 - m_full)) * area_scale
        tv_term = tv_norm(M, beta=tv_beta)
        loss = l1_coeff * l1_term + tv_coeff * tv_term + score
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            M.clamp_(0.0, 1.0)

    with torch.no_grad():
        m_final = F.interpolate(M, size=(H, W), mode="bilinear", align_corners=False)
        if smooth_upsampled_sigma > 0:
            m_final = gaussian_blur_normalized(m_final, sigma=smooth_upsampled_sigma)
        m_final = m_final.clamp(0.0, 1.0)
        saliency = (1.0 - m_final)[0, 0].cpu().numpy()
    return saliency


# ==============================================================================
# Cached Image & Mask Computation (Memory + Disk Cache for Instant Switching)
# ==============================================================================
def _load_or_compute_saliency(img_bytes: bytes, x0: torch.Tensor, t_idx: int, num_iters: int) -> np.ndarray:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.md5(img_bytes).hexdigest()[:12]
    cache_path = CACHE_DIR / f"saliency_{digest}_it{int(num_iters)}.npy"
    if cache_path.exists():
        try:
            arr = np.load(cache_path)
            if isinstance(arr, np.ndarray) and arr.shape == (MODEL_SIZE, MODEL_SIZE):
                return arr.astype(np.float32)
        except Exception:
            pass

    saliency = optimize_meaningful_perturbation(x0, target_class=t_idx, num_iters=num_iters)
    try:
        np.save(cache_path, saliency.astype(np.float32))
    except Exception:
        pass
    return saliency


@st.cache_data(show_spinner="Đang học bản đồ nhiệt Meaningful Perturbation cho ảnh này...")
def compute_image_assets(img_bytes: bytes, num_iters: int = 250):
    _, device, _, _, _, _ = load_googlenet()
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    x0 = pil_to_tensor(pil_img, device=device, size=MODEL_SIZE)
    top5 = predict_topk(x0, k=5)
    t_idx, t_name, p_orig = top5[0]
    saliency = _load_or_compute_saliency(img_bytes, x0, t_idx=t_idx, num_iters=num_iters)
    img_224_np = tensor_to_np(x0)
    return {
        "img_224_np": img_224_np,
        "t_idx": t_idx,
        "t_name": t_name,
        "p_orig": p_orig,
        "top5_orig": top5,
        "saliency": saliency,
    }


@st.cache_data(show_spinner=False)
def get_blurred_np(img_bytes: bytes, sigma: float) -> np.ndarray:
    _, device, _, _, _, _ = load_googlenet()
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    x0 = pil_to_tensor(pil_img, device=device, size=MODEL_SIZE)
    with torch.no_grad():
        x_blur = gaussian_blur_normalized(x0, sigma=float(sigma))
    return tensor_to_np(x_blur)


def build_overlay_pil(
    img_224_np: np.ndarray,
    saliency: np.ndarray,
    show_overlay: bool,
    alpha: float,
    size: int = DISPLAY_SIZE,
) -> Image.Image:
    base = img_224_np.astype(np.float32)
    if show_overlay and alpha > 0:
        sal_norm = np.clip(saliency, 0.0, 1.0)
        heat_rgb = plt.get_cmap("jet")(sal_norm)[..., :3].astype(np.float32)
        blended = np.clip((1.0 - alpha) * base + alpha * heat_rgb, 0.0, 1.0)
    else:
        blended = base
    pil_224 = Image.fromarray((blended * 255).astype(np.uint8))
    return pil_224.resize((size, size), Image.Resampling.BICUBIC)


def draw_box_on_pil(img_np: np.ndarray, box: tuple, color=(235, 45, 45), width: int = 4) -> Image.Image:
    x1, y1, x2, y2 = box
    pil_img = Image.fromarray((np.clip(img_np, 0.0, 1.0) * 255).astype(np.uint8))
    pil_big = pil_img.resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.Resampling.BICUBIC)
    scale = DISPLAY_SIZE / float(MODEL_SIZE)
    draw = ImageDraw.Draw(pil_big)
    draw.rectangle(
        [
            int(round(x1 * scale)),
            int(round(y1 * scale)),
            int(round(x2 * scale)),
            int(round(y2 * scale)),
        ],
        outline=color,
        width=width,
    )
    return pil_big


@torch.no_grad()
def evaluate_box(
    img_bytes: bytes,
    t_idx: int,
    box: tuple,
    mode: str,
    sigma: float,
    noise_seed: int = 42,
):
    model, device, _, labels, mean, std = load_googlenet()
    x1, y1, x2, y2 = box
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    x0 = pil_to_tensor(pil_img, device=device, size=MODEL_SIZE)

    box_mask = torch.ones((1, 1, MODEL_SIZE, MODEL_SIZE), device=device)
    box_mask[:, :, y1:y2, x1:x2] = 0.0

    if mode == "blur":
        x_blur_np = get_blurred_np(img_bytes, sigma=float(sigma))
        x_blur = torch.from_numpy(x_blur_np).permute(2, 0, 1).unsqueeze(0).to(device)
    else:
        x_blur = None

    torch.manual_seed(noise_seed)
    x_pert = apply_perturbation(x0, box_mask, mean=mean, mode=mode, x_blur=x_blur)
    probs = F.softmax(model(normalize_img(x_pert, mean, std)), dim=1)[0]
    p_pert = float(probs[t_idx].item())
    top5_pert = topk_from_probs(probs, labels, k=5)
    return tensor_to_np(x_pert), p_pert, top5_pert


def plot_top5_bars(top5_pert, orig_label: str, p_orig: float):
    labels = [name for _, name, _ in top5_pert][::-1]
    values = [p for _, _, p in top5_pert][::-1]
    bar_colors = ["#d62728" if lbl == orig_label else "#3b82f6" for lbl in labels]

    fig, ax = plt.subplots(figsize=(5.6, 4.4), dpi=130)
    bars = ax.barh(labels, values, color=bar_colors, alpha=0.9, height=0.62)
    ax.axvline(p_orig, color="#111827", linestyle="--", lw=1.6, label=f"Gốc '{orig_label}' ({p_orig:.3f})")
    for bar, val in zip(bars, values):
        ax.text(min(val + 0.02, 0.96), bar.get_y() + bar.get_height() / 2.0, f"{val:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Xác suất Softmax", fontsize=10)
    ax.set_title("Top-5 dự đoán trực tiếp sau khi che khung", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    return fig


def call_st_cropper_safe(pil_img: Image.Image, default_box_224: tuple, realtime: bool, key: str):
    """Call st_cropper across versions safely; returns (x1, y1, x2, y2) in 224x224 coords."""
    x1_d, y1_d, x2_d, y2_d = default_box_224
    canvas_size = float(pil_img.width)
    scale_up = canvas_size / float(MODEL_SIZE)
    # st_cropper default_coords expects (xl, xr, yt, yb)
    default_coords_disp = (
        int(round(x1_d * scale_up)),
        int(round(x2_d * scale_up)),
        int(round(y1_d * scale_up)),
        int(round(y2_d * scale_up)),
    )

    sig = inspect.signature(st_cropper).parameters
    kwargs = {
        "realtime_update": realtime,
        "box_color": "#FF2B2B",
        "aspect_ratio": None,
        "return_type": "box",
        "key": key,
    }
    if "default_coords" in sig:
        kwargs["default_coords"] = default_coords_disp
    if "should_resize_image" in sig:
        kwargs["should_resize_image"] = False
    if "stroke_width" in sig:
        kwargs["stroke_width"] = 3

    rect = st_cropper(pil_img, **kwargs)
    if not isinstance(rect, dict) or rect.get("width", 0) <= 0 or rect.get("height", 0) <= 0:
        return default_box_224

    scale_down = MODEL_SIZE / canvas_size
    x1 = int(round(rect["left"] * scale_down))
    y1 = int(round(rect["top"] * scale_down))
    x2 = int(round((rect["left"] + rect["width"]) * scale_down))
    y2 = int(round((rect["top"] + rect["height"]) * scale_down))

    x1 = max(0, min(MODEL_SIZE - 4, x1))
    y1 = max(0, min(MODEL_SIZE - 4, y1))
    x2 = max(x1 + 4, min(MODEL_SIZE, x2))
    y2 = max(y1 + 4, min(MODEL_SIZE, y2))
    return (x1, y1, x2, y2)


# ==============================================================================
# Streamlit UI Entrypoint
# ==============================================================================
def main():
    st.set_page_config(
        page_title="Demo 3 — Kiểm chứng Bản đồ nhiệt & Thiên kiến (Meaningful Perturbation)",
        page_icon="🎯",
        layout="wide",
    )

    _, _, device_label, _, _, _ = load_googlenet()

    if "cropper_version" not in st.session_state:
        st.session_state.cropper_version = 0
    if "active_box" not in st.session_state:
        st.session_state.active_box = TENCH_PRESETS["Khung A: Người / Tay cầm (Thiên kiến)"]
    if "last_img_id" not in st.session_state:
        st.session_state.last_img_id = None

    # Sidebar Controls
    st.sidebar.title("Cấu hình Demo 3")
    st.sidebar.caption(f"Thiết bị: **{device_label}**\n\nMô hình: **GoogLeNet (ImageNet-1K)**")

    source_type = st.sidebar.radio(
        "Nguồn ảnh đầu vào",
        ["Ảnh mẫu trong bài báo", "Tải ảnh từ máy tính"],
        horizontal=False,
    )

    img_bytes = None
    img_id = None
    selected_key = None

    if source_type == "Ảnh mẫu trong bài báo":
        available_keys = [k for k, (_, p) in PAPER_IMAGE_FILES.items() if p.exists()]
        if not available_keys:
            st.error(f"Không tìm thấy thư mục ảnh mẫu tại `{BASE_DIR / 'demo_images'}`.")
            st.stop()
        default_idx = available_keys.index("tench") if "tench" in available_keys else 0
        selected_key = st.sidebar.selectbox(
            "Chọn ảnh mẫu",
            options=available_keys,
            index=default_idx,
            format_func=lambda k: PAPER_IMAGE_FILES[k][0],
        )
        img_path = PAPER_IMAGE_FILES[selected_key][1]
        img_bytes = img_path.read_bytes()
        img_id = f"sample_{selected_key}"
    else:
        uploaded = st.sidebar.file_uploader(
            "Tải ảnh lên (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded is None:
            st.info("Hãy tải một ảnh lên ở thanh bên trái (hoặc chuyển sang **Ảnh mẫu trong bài báo**).")
            st.stop()
        img_bytes = uploaded.getvalue()
        img_id = f"upload_{hashlib.md5(img_bytes).hexdigest()[:10]}"

    # Reset default box when switching image
    if st.session_state.last_img_id != img_id:
        st.session_state.last_img_id = img_id
        st.session_state.cropper_version += 1
        if selected_key == "tench":
            st.session_state.active_box = TENCH_PRESETS["Khung A: Người / Tay cầm (Thiên kiến)"]
        else:
            st.session_state.active_box = (64, 64, 160, 160)

    st.sidebar.divider()
    st.sidebar.subheader("Chiến lược nhiễu (3 toán tử bài báo)")
    mode_map = {
        "Gaussian Blur (Φ_blur)": "blur",
        "Constant — Màu trung bình (Φ_const)": "constant",
        "Gaussian Noise (Φ_noise)": "noise",
    }
    mode_label = st.sidebar.selectbox("Loại nhiễu trong khung", list(mode_map.keys()), index=0)
    pert_mode = mode_map[mode_label]

    sigma = 10
    if pert_mode == "blur":
        sigma = st.sidebar.slider("Độ mờ Gaussian (σ)", min_value=2, max_value=20, value=10, step=2)

    noise_seed = 42
    if pert_mode == "noise":
        noise_seed = st.sidebar.number_input("Seed nhiễu ngẫu nhiên", min_value=0, max_value=9999, value=42, step=1)

    st.sidebar.divider()
    st.sidebar.subheader("Bản đồ nhiệt (Mask Overlay)")
    show_overlay = st.sidebar.checkbox("Hiển thị phủ bản đồ nhiệt", value=True)
    overlay_alpha = st.sidebar.slider("Độ đậm lớp phủ (alpha)", 0.0, 0.85, 0.45, 0.05, disabled=not show_overlay)
    opt_iters = st.sidebar.slider("Số vòng lặp học mặt nạ", 100, 300, 250, 50)

    st.sidebar.divider()
    st.sidebar.subheader("Cách điều chỉnh khung làm mờ")
    interaction_modes = ["Kéo & đổi kích thước bằng chuột", "Chỉnh tọa độ bằng thanh trượt"]
    if not HAS_CROPPER:
        interaction_modes = ["Chỉnh tọa độ bằng thanh trượt"]
        st.sidebar.warning(
            "Chưa cài `streamlit-cropper` nên đang dùng thanh trượt.\n\n"
            "Cài thêm để kéo/resize khung trực tiếp bằng chuột:\n`pip install streamlit-cropper`"
        )

    control_mode = st.sidebar.radio("Phương thức chọn khung", interaction_modes, index=0)
    realtime_drag = True
    if control_mode == "Kéo & đổi kích thước bằng chuột":
        realtime_drag = st.sidebar.checkbox("Cập nhật tức thì khi đang kéo", value=True)

    # Quick Demo 3A presets when viewing 'tench'
    if selected_key == "tench":
        st.sidebar.divider()
        st.sidebar.subheader("Preset nhanh Demo 3A (Slide 42)")
        for preset_name, preset_box in TENCH_PRESETS.items():
            if st.sidebar.button(preset_name, use_container_width=True):
                st.session_state.active_box = preset_box
                st.session_state.cropper_version += 1
                st.rerun()

    # Compute Saliency Mask (Cached in memory & disk)
    assets = compute_image_assets(img_bytes, num_iters=opt_iters)
    img_224_np = assets["img_224_np"]
    t_idx = assets["t_idx"]
    t_name = assets["t_name"]
    p_orig = assets["p_orig"]
    saliency = assets["saliency"]

    # Page Header
    st.title("🎯 Demo 3: Kiểm Chứng Thiên Kiến & Bản Đồ Nhiệt Tương Tác")
    st.markdown(
        "Kéo hoặc thay đổi kích thước **khung đỏ** trực tiếp trên ảnh (kèm lớp phủ *Mask Overlay*) "
        "để kiểm chứng vùng nào thực sự quyết định dự đoán của **GoogLeNet**."
    )

    # Interactive Box Selection + Live Inference
    col_canvas, col_pert, col_chart = st.columns([1.25, 1.0, 1.15], gap="medium")

    cropper_pil = build_overlay_pil(
        img_224_np, saliency, show_overlay=show_overlay, alpha=overlay_alpha, size=CROPPER_SIZE
    )
    overlay_pil = build_overlay_pil(
        img_224_np, saliency, show_overlay=show_overlay, alpha=overlay_alpha, size=DISPLAY_SIZE
    )

    with col_canvas:
        st.subheader("1. Bản đồ nhiệt & Kéo/Resize khung")
        if control_mode == "Kéo & đổi kích thước bằng chuột" and HAS_CROPPER:
            st.caption("Kéo bên trong khung đỏ để di chuyển; kéo 4 góc hoặc cạnh để thay đổi kích thước.")
            current_box = call_st_cropper_safe(
                cropper_pil,
                default_box_224=st.session_state.active_box,
                realtime=realtime_drag,
                key=f"cropper_{img_id}_{st.session_state.cropper_version}",
            )
        else:
            x1_0, y1_0, x2_0, y2_0 = st.session_state.active_box
            cx_0 = (x1_0 + x2_0) // 2
            cy_0 = (y1_0 + y2_0) // 2
            bw_0 = max(16, x2_0 - x1_0)
            bh_0 = max(16, y2_0 - y1_0)

            s_col1, s_col2 = st.columns(2)
            with s_col1:
                cx = st.slider("Tâm X", 8, MODEL_SIZE - 8, cx_0, 2, key=f"cx_{img_id}_{st.session_state.cropper_version}")
                bw = st.slider("Chiều rộng", 16, MODEL_SIZE, bw_0, 4, key=f"bw_{img_id}_{st.session_state.cropper_version}")
            with s_col2:
                cy = st.slider("Tâm Y", 8, MODEL_SIZE - 8, cy_0, 2, key=f"cy_{img_id}_{st.session_state.cropper_version}")
                bh = st.slider("Chiều cao", 16, MODEL_SIZE, bh_0, 4, key=f"bh_{img_id}_{st.session_state.cropper_version}")

            x1 = max(0, cx - bw // 2)
            x2 = min(MODEL_SIZE, cx + bw // 2)
            y1 = max(0, cy - bh // 2)
            y2 = min(MODEL_SIZE, cy + bh // 2)
            current_box = (x1, y1, max(x1 + 4, x2), max(y1 + 4, y2))

            overlay_with_box = draw_box_on_pil(
                np.asarray(overlay_pil.resize((MODEL_SIZE, MODEL_SIZE))) / 255.0,
                current_box,
            )
            st.image(overlay_with_box, use_container_width=True)

        # Preserve active_box across mode switches without resetting cropper_version
        st.session_state.active_box = current_box

    # Run live model inference on the selected box
    x_pert_np, p_pert, top5_pert = evaluate_box(
        img_bytes=img_bytes,
        t_idx=t_idx,
        box=current_box,
        mode=pert_mode,
        sigma=float(sigma),
        noise_seed=int(noise_seed),
    )

    delta = p_pert - p_orig
    x1, y1, x2, y2 = current_box
    box_area_pct = ((x2 - x1) * (y2 - y1)) / float(MODEL_SIZE * MODEL_SIZE) * 100.0

    with col_pert:
        st.subheader("2. Ảnh sau khi che khung")
        st.caption(f"Toán tử: **{mode_label}**" + (f" (σ = {sigma})" if pert_mode == "blur" else ""))
        pert_pil = draw_box_on_pil(x_pert_np, current_box)
        st.image(pert_pil, use_container_width=True)
        if delta < -0.2:
            st.error(f"**'{t_name}'**: `{p_orig:.3f}` ➔ **`{p_pert:.3f}`** (Chênh lệch: `{delta:+.3f}`)")
        elif delta > 0.05:
            st.success(f"**'{t_name}'**: `{p_orig:.3f}` ➔ **`{p_pert:.3f}`** (Chênh lệch: `{delta:+.3f}`)")
        else:
            st.warning(f"**'{t_name}'**: `{p_orig:.3f}` ➔ **`{p_pert:.3f}`** (Chênh lệch: `{delta:+.3f}`)")

    with col_chart:
        st.subheader("3. Top-5 dự đoán trực tiếp")
        st.caption("Cột đỏ là lớp gốc ban đầu; đường đứt nét là xác suất gốc trước khi che.")
        fig = plot_top5_bars(top5_pert, orig_label=t_name, p_orig=p_orig)
        st.pyplot(fig)
        plt.close(fig)

    # Live Summary Metrics Row
    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Nhãn gốc (Top-1)", t_name)
    m2.metric("Xác suất gốc", f"{p_orig:.4f}")
    m3.metric("Xác suất sau khi che", f"{p_pert:.4f}", delta=f"{delta:+.4f}")
    m4.metric("Khung che (224×224)", f"{x1},{y1} → {x2},{y2}", delta=f"{box_area_pct:.1f}% ảnh", delta_color="off")

    # Optional Side-by-Side Comparison Expander for Demo 3A (Slide 42)
    if selected_key == "tench":
        with st.expander("📊 Xem nhanh so sánh song song Demo 3A: Khung A (Người/Tay cầm) vs. Khung B (Con cá)"):
            box_a = TENCH_PRESETS["Khung A: Người / Tay cầm (Thiên kiến)"]
            box_b = TENCH_PRESETS["Khung B: Con cá (Vật thể chính)"]
            xp_a, p_a, _ = evaluate_box(img_bytes, t_idx, box_a, mode="blur", sigma=10.0)
            xp_b, p_b, _ = evaluate_box(img_bytes, t_idx, box_b, mode="blur", sigma=10.0)

            c1, c2, c3 = st.columns(3)
            with c1:
                st.image(
                    build_overlay_pil(img_224_np, saliency, show_overlay=True, alpha=0.45),
                    caption=f"Phủ bản đồ nhiệt — '{t_name}' ({p_orig:.3f})",
                    use_container_width=True,
                )
            with c2:
                st.image(
                    draw_box_on_pil(xp_a, box_a),
                    caption=f"Khung A (Người / Tay cầm): {p_orig:.3f} ➔ {p_a:.3f}",
                    use_container_width=True,
                )
            with c3:
                st.image(
                    draw_box_on_pil(xp_b, box_b),
                    caption=f"Khung B (Con cá): {p_orig:.3f} ➔ {p_b:.3f}",
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
