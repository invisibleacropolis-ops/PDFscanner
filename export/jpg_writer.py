import os
import cv2

def write_jpg_pages(pages: dict, output_dir: str, basename: str, quality: int = 95) -> list:
    os.makedirs(output_dir, exist_ok=True)
    paths = []
    for name, img in pages.items():
        path = os.path.join(output_dir, f"{basename}_{name}.jpg")
        cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        paths.append(path)
    return paths
