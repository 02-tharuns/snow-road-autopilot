"""Load a trained model and predict the class map for one camera frame (used by the driving loop)."""
import numpy as np
import torch
import torch.nn.functional as F

from perception.dataset import to_tensor
from perception.train import load_model


class LanePerception:
    def __init__(self, model_dir, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = load_model(model_dir).to(self.device).eval()

    @torch.no_grad()
    def predict(self, bgr):
        """bgr: HxWx3 uint8 -> (class map HxW uint8, probabilities 4xHxW float32)."""
        x = to_tensor(bgr)[None].to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            logits = self.model(pixel_values=x).logits
        logits = F.interpolate(logits.float(), size=bgr.shape[:2], mode="bilinear", align_corners=False)
        prob = logits.softmax(1)[0]
        return prob.argmax(0).byte().cpu().numpy(), prob.cpu().numpy()
