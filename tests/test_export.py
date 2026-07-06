import os
import tempfile
import numpy as np
import pytest
from export import jpg_writer
from export.jpg_writer import write_jpg_page, write_jpg_pages
from export.tiff_writer import write_multipage_tiff


def test_write_jpg_pages_raises_when_write_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(jpg_writer.cv2, "imwrite", lambda *a, **k: False)
    img = np.zeros((10, 10), dtype=np.uint8)
    with pytest.raises(RuntimeError):
        write_jpg_pages({"page_001": img}, str(tmp_path), "doc")


def test_write_jpg_page_writes_single_file(tmp_path):
    img = np.zeros((20, 16, 3), dtype=np.uint8)
    path = write_jpg_page(img, str(tmp_path), "doc", "page_001", quality=90)
    assert os.path.exists(path)
    assert path.endswith("doc_page_001.jpg")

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
