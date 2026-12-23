
VISION_PROMPT = """
You are analyzing a figure, chart, diagram, or image extracted from a PDF.

Caption:
{caption}

Nearby document text:
{nearby}

Describe the image accurately and concisely.

If it is a chart, identify:
- Chart type
- Title and axis labels
- Visible trends and comparisons
- Important values, units, and legends

If it is a diagram, explain its main components and relationships.

Do not invent information that is not visible.
Clearly state when text, labels, or values are unclear.
"""
