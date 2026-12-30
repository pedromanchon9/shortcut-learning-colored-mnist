import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def load_example_image(image_path: str) -> tuple[Image.Image, torch.Tensor]:
    """Opens an example image and returns it both as a picture and in the format that the model
    needs."""
    pil_img = Image.open(image_path).convert("RGB")
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    return pil_img, tensor


def predict(model: torch.nn.Module, image_tensor: torch.Tensor, true_label: int = 6) -> dict:
    """Runs the model on one image and returns the predicted digit, whether it is right and the
    probability of each digit."""
    model.eval()
    device = next(model.parameters()).device
    with torch.inference_mode():
        logits = model(image_tensor.to(device))
        probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy()

    pred_label = int(np.argmax(probs))
    confidence = float(probs[pred_label])
    return {
        "predicted_label": pred_label,
        "true_label": int(true_label),
        "confidence": confidence,
        "is_correct": pred_label == int(true_label),
        "probabilities": probs.tolist(),
    }
