import fitz

from export.markdown_writer import MarkdownExportOptions, convert_pdf_to_markdown


def test_convert_pdf_to_markdown_writes_real_markdown(tmp_path):
    summary = convert_pdf_to_markdown(
        "tests\\fixtures\\test_doc.pdf",
        MarkdownExportOptions(output_dir=str(tmp_path)),
    )

    markdown_path = tmp_path / "test_doc" / "test_doc.md"
    assert summary.markdown_path == str(markdown_path)
    assert markdown_path.exists()

    markdown = markdown_path.read_text(encoding="utf-8")
    assert "PDF Scanner Test Document" in markdown
    assert "Page 1 - Digital Born Content" in markdown
    assert summary.output_dir == str(tmp_path / "test_doc")
    assert summary.artifacts_dir == str(tmp_path / "test_doc" / "artifacts")


def test_convert_pdf_to_markdown_preserves_emphasized_text_content(tmp_path):
    pdf_path = tmp_path / "emphasis.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 90), "Plain text before", fontsize=12, fontname="helv")
    page.insert_text((72, 120), "Bold Statement", fontsize=14, fontname="Helvetica-Bold")
    page.insert_text((72, 150), "Italic Statement", fontsize=14, fontname="Helvetica-Oblique")
    doc.save(pdf_path)
    doc.close()

    summary = convert_pdf_to_markdown(
        str(pdf_path),
        MarkdownExportOptions(output_dir=str(tmp_path)),
    )

    markdown = (tmp_path / "emphasis" / "emphasis.md").read_text(encoding="utf-8")
    assert "Bold Statement" in markdown
    assert "Italic Statement" in markdown
    assert summary.markdown_path.endswith("emphasis.md")
