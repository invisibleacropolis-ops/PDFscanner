import argparse
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from export.markdown_writer import MarkdownExportOptions, convert_pdf_to_markdown


def main():
    parser = argparse.ArgumentParser(description="Convert a real PDF to Markdown with Docling.")
    parser.add_argument("pdf_path", help="Path to a real PDF file.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output root. Defaults to a temporary acceptance folder.",
    )
    args = parser.parse_args()

    pdf_path = os.path.abspath(args.pdf_path)
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(pdf_path)
    if not pdf_path.lower().endswith(".pdf"):
        raise ValueError("Acceptance input must be a PDF.")

    output_dir = args.output_dir or tempfile.mkdtemp(prefix="pdfscanner_markdown_")
    summary = convert_pdf_to_markdown(
        pdf_path,
        MarkdownExportOptions(output_dir=output_dir, include_images=True),
    )

    if not os.path.exists(summary.markdown_path):
        raise AssertionError(f"Markdown file was not written: {summary.markdown_path}")
    if os.path.getsize(summary.markdown_path) == 0:
        raise AssertionError(f"Markdown file is empty: {summary.markdown_path}")
    if not os.path.isdir(summary.artifacts_dir):
        raise AssertionError(f"Artifacts directory was not created: {summary.artifacts_dir}")

    print(f"Markdown: {summary.markdown_path}")
    print(f"Artifacts: {summary.artifacts_dir}")


if __name__ == "__main__":
    main()
