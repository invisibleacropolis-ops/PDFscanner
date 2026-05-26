from PIL import Image
import numpy as np

def write_multipage_tiff(pages: list, output_path: str) -> str:
    if not pages:
        raise ValueError("No pages to write")
    pil_images = []
    for img in pages:
        if img.ndim == 2:
            pil_images.append(Image.fromarray(img))
        else:
            pil_images.append(Image.fromarray(img))
    pil_images[0].save(
        output_path, format="TIFF", save_all=True,
        append_images=pil_images[1:], compression="lzw"
    )
    return output_path
