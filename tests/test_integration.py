import os
import tempfile
from config import PipelineConfig
from pipeline.engine import PipelineEngine
from pipeline.render import render_page, page_count
from export.jpg_writer import write_jpg_pages
from export.tiff_writer import write_multipage_tiff

def test_full_pipeline():
    pdf_path = os.path.join("tests", "fixtures", "test_doc.pdf")
    config = PipelineConfig.defaults()
    engine = PipelineEngine(config)
    total = page_count(pdf_path)
    assert total == 3

    pages = {}
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(total):
            img = render_page(pdf_path, i, config.target_size)
            assert img is not None
            result = engine.process(img, f"page_{i+1:03d}")
            assert result.clarity_report.overall >= 0
            assert result.page_type in ("digital", "flatbed", "photo")
            pages[result.page_ref] = result.final_image

        paths = write_jpg_pages(pages, tmp, "output")
        assert len(paths) == total
        for p in paths:
            assert os.path.exists(p)
            assert os.path.getsize(p) > 0

        tiff_path = write_multipage_tiff(list(pages.values()),
                                          os.path.join(tmp, "output.tiff"))
        assert os.path.exists(tiff_path)
        assert os.path.getsize(tiff_path) > 0
