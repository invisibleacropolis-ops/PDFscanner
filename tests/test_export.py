import os
import tempfile
import numpy as np
from export.jpg_writer import write_jpg_pages
from export.tiff_writer import write_multipage_tiff

def test_write_jpg_pages():
    img = np.random.randint(0, 256, (300, 200), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as tmp:
        paths = write_jpg_pages({"page_001": img, "page_002": img}, tmp, "testdoc")
        assert len(paths) == 2
        assert os.path.exists(paths[0])
        assert paths[0].endswith(".jpg")

def test_write_multipage_tiff():
    img = np.random.randint(0, 256, (300, 200), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as tmp:
        outpath = os.path.join(tmp, "testdoc.tiff")
        result = write_multipage_tiff([img, img], outpath)
        assert os.path.exists(result)
