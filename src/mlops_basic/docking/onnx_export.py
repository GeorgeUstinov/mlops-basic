from pathlib import Path

import onnx
import torch
from torch import Tensor, nn

from mlops_basic.docking.features import FP_SIZE, N_FEATURES
from mlops_basic.docking.inference import DockingPredictor


class ExportableDockingModel(nn.Module):
    """Combine descriptor standardization and docking MLP."""

    descriptor_mean: Tensor
    descriptor_scale: Tensor

    def __init__(self, predictor: DockingPredictor) -> None:
        super().__init__()

        self.model = predictor.model

        self.register_buffer(
            "descriptor_mean",
            torch.from_numpy(predictor.descriptor_mean.copy()),
        )

        self.register_buffer(
            "descriptor_scale",
            torch.from_numpy(predictor.descriptor_scale.copy()),
        )

    def forward(self, features: Tensor) -> Tensor:
        fingerprints = features[:, :FP_SIZE]
        descriptors = features[:, FP_SIZE:]

        normalized = (descriptors - self.descriptor_mean) / self.descriptor_scale

        combined = torch.cat(
            [fingerprints, normalized],
            dim=1,
        )

        return self.model(combined)


def export_checkpoint(
    checkpoint_path: Path,
    output_path: Path,
) -> None:
    """Export a PyTorch checkpoint to ONNX."""
    predictor = DockingPredictor(checkpoint_path)

    model = ExportableDockingModel(predictor)
    model.eval()

    example = torch.zeros(
        2,
        N_FEATURES,
        dtype=torch.float32,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        (example,),
        str(output_path),
        input_names=["features"],
        output_names=["docking_score"],
        dynamic_shapes={
            "features": {
                0: torch.export.Dim("batch", min=1),
            }
        },
        opset_version=18,
        dynamo=True,
        external_data=False,
    )

    onnx.checker.check_model(str(output_path))

    print(f"ONNX model saved to {output_path}")
