from __future__ import annotations

import logging
import re

from generation.prompt_templates import VISION_PROMPT
from models import ExtractedFigure

logger = logging.getLogger(__name__)


class VisionAnalyzer:
    def __init__(self, client=None, resolve=None):
        self.client = client
        self.resolve = resolve

    def analyze(self, figures: list[ExtractedFigure]) -> list[ExtractedFigure]:
        for figure in figures:
            if self.client is not None:
                described = self._describe_with_model(figure)
                if described:
                    figure.description = described
                    figure.description_source = "claude"
                    figure.uncertainty = 0.4 if re.search(r"unclear|cannot|not visible", described, re.I) else 0.2
                    continue
            joined = " ".join(part for part in (figure.caption.strip(), figure.nearby_text.strip()) if part).strip()
            if joined:
                figure.description = joined
                figure.description_source = "document_text"
                figure.uncertainty = 0.45
            else:
                figure.description = "An image region is present, but no caption or nearby text was extracted."
                figure.description_source = "none"
                figure.uncertainty = 0.9
        return figures

    def _describe_with_model(self, figure: ExtractedFigure) -> str | None:
        if self.resolve is None or not figure.image_path:
            return None
        path = self.resolve(figure.image_path)
        if path is None or not path.exists():
            return None
        try:
            prompt = VISION_PROMPT.format(caption=figure.caption or "(none)", nearby=figure.nearby_text[:1500] or "(none)")
            return self.client.complete(prompt, images=[("image/png", path.read_bytes())], max_tokens=500).strip()
        except Exception as exc:
            logger.warning("Vision model call failed: %s", exc)
            return None
