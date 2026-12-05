from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import timm
import torch
import torch.nn as nn

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("export_to_onnx")


def resolve_classifier_linear(model: nn.Module) -> nn.Linear | None:
    candidate = model.get_classifier() if hasattr(model, "get_classifier") else None
    if isinstance(candidate, nn.Linear):
        return candidate
    for attr_name in ("head", "fc", "classifier"):
        attr_mod = getattr(model, attr_name, None)
        if isinstance(attr_mod, nn.Linear):
            return attr_mod
        if isinstance(attr_mod, nn.Module):
            for sub_mod in reversed(list(attr_mod.modules())):
                if isinstance(sub_mod, nn.Linear):
                    return sub_mod
    return None


class DualOutputCamWrapper(nn.Module):
    """Wrap a timm model to output both prediction logits and spatial feature maps for browser CAM."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone.forward_features(image)
        logits = self.backbone.forward_head(features)
        if features.ndim == 4:
            # CNN feature map (B, C, H, W) used directly for weighted Class Activation Map
            spatial_map = features
        else:
            # ViT token sequence fallback: project spatial patch tokens into 2D grid if possible
            if features.ndim == 3 and features.shape[1] > 1:
                patch_tokens = features[:, 1:, :]
                n_tokens = patch_tokens.shape[1]
                side = int(n_tokens**0.5)
                if side * side == n_tokens:
                    spatial_map = patch_tokens.transpose(1, 2).reshape(
                        features.shape[0], features.shape[2], side, side
                    )
                else:
                    spatial_map = patch_tokens.transpose(1, 2).unsqueeze(-1)
            else:
                spatial_map = features.unsqueeze(-1).unsqueeze(-1)
        return logits, spatial_map


def export_checkpoint_to_onnx(
    checkpoint_path: Path,
    model_name_override: str | None,
    output_dir: Path,
    train_prior: float,
    true_prior: float,
) -> tuple[Path, Path]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_name = model_name_override or ckpt.get("model_name")
    if not model_name:
        raise ValueError("model_name tidak ditemukan di checkpoint; berikan --model-name.")

    state_dict = ckpt.get("state_dict_ema") or ckpt.get("state_dict") or ckpt
    ckpt_config = ckpt.get("config", {})
    global_pool = ckpt_config.get("global_pool")
    create_kwargs: dict[str, object] = {"pretrained": False, "num_classes": 1}
    if global_pool is not None:
        create_kwargs["global_pool"] = global_pool

    backbone = timm.create_model(str(model_name), **create_kwargs)
    backbone.load_state_dict(state_dict, strict=True)
    backbone.eval()

    data_config = timm.data.resolve_model_data_config(backbone)
    input_size = [int(dim) for dim in data_config["input_size"]]
    mean = [float(val) for val in data_config["mean"]]
    std = [float(val) for val in data_config["std"]]

    classifier_linear = resolve_classifier_linear(backbone)
    cam_weights: list[float] = []
    if classifier_linear is not None:
        cam_weights = [float(w) for w in classifier_linear.weight.detach().reshape(-1).tolist()]

    wrapper = DualOutputCamWrapper(backbone)
    wrapper.eval()
    dummy_input = torch.randn(1, *input_size, dtype=torch.float32)

    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / "isic2024_vision.onnx"
    meta_path = output_dir / "model_meta.json"

    torch.onnx.export(
        wrapper,
        dummy_input,
        str(onnx_path),
        opset_version=17,
        input_names=["image"],
        output_names=["logits", "feature_map"],
        dynamic_axes={
            "image": {0: "batch_size"},
            "logits": {0: "batch_size"},
            "feature_map": {0: "batch_size"},
        },
        do_constant_folding=True,
    )

    meta_payload = {
        "model_name": str(model_name),
        "run_name": str(ckpt_config.get("run_name") or ckpt.get("backbone_key") or checkpoint_path.stem),
        "input_size": input_size,
        "mean": mean,
        "std": std,
        "train_prior": train_prior,
        "true_prior": true_prior,
        "cam_weights": cam_weights,
        "global_pool": global_pool or "default_avg",
        "metrics": ckpt.get("best_metrics", {}),
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    logger.info("Exported ONNX: %s (%.2f MB)", onnx_path, onnx_path.stat().st_size / (1024**2))
    logger.info("Exported metadata: %s (cam_weights=%d)", meta_path, len(cam_weights))
    return onnx_path, meta_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ekspor checkpoint ISIC 2024 (.pt) ke ONNX dual-output (logits + feature_map) untuk Web PWA."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path ke file checkpoint .pt (mis. checkpoints/B3_mobilenetv4_conv_s_best.pt)",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Nama model timm jika tidak tersimpan di metadata checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "web" / "models",
        help="Folder tujuan file isic2024_vision.onnx dan model_meta.json.",
    )
    parser.add_argument(
        "--train-prior",
        type=float,
        default=1.0 / 31.0,
        help="Prior kelas positif saat training (default 1/31 untuk rasio sampling 1:30).",
    )
    parser.add_argument(
        "--true-prior",
        type=float,
        default=393.0 / 401059.0,
        help="Prior prevalensi nyata ISIC 2024 untuk Bayes prior-odds recalibration.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_checkpoint_to_onnx(
        checkpoint_path=args.checkpoint,
        model_name_override=args.model_name,
        output_dir=args.output_dir,
        train_prior=args.train_prior,
        true_prior=args.true_prior,
    )


if __name__ == "__main__":
    main()
