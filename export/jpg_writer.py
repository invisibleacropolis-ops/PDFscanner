import os
import cv2


def write_jpg_page(image, output_dir: str, basename: str, page_ref: str, quality: int = 95) -> str:
    """Write a single page's JPG and return its path.

    Used for streaming export so the output folder fills up as each page is
    processed instead of all at once at the end.
    """
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{basename}_{page_ref}.jpg")
    if not cv2.imwrite(path, image, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        raise RuntimeError(f"Failed to write JPG: {path}")
    return path


def write_jpg_pages(pages: dict, output_dir: str, basename: str, quality: int = 95) -> list:
    os.makedirs(output_dir, exist_ok=True)
    return [
        write_jpg_page(img, output_dir, basename, name, quality)
        for name, img in pages.items()
    ]
