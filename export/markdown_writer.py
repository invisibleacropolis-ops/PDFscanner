import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MarkdownExportOptions:
    output_dir: str
    include_images: bool = True


@dataclass(frozen=True)
class MarkdownExportSummary:
    output_dir: str
    markdown_path: str
    artifacts_dir: str


def convert_pdf_to_markdown(pdf_path: str, options: MarkdownExportOptions) -> MarkdownExportSummary:
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling_core.types.doc import ImageRefMode

    source = Path(pdf_path)
    basename = source.stem
    output_dir = Path(options.output_dir) / basename
    artifacts_dir = output_dir / "artifacts"
    markdown_path = output_dir / f"{basename}.md"

    output_dir.mkdir(parents=True, exist_ok=True)
    if options.include_images:
        artifacts_dir.mkdir(parents=True, exist_ok=True)

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = True
    pipeline_options.do_table_structure = True
    pipeline_options.generate_picture_images = options.include_images

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )
    result = converter.convert(source)
    result.document.save_as_markdown(
        markdown_path,
        artifacts_dir=artifacts_dir if options.include_images else None,
        image_mode=ImageRefMode.REFERENCED if options.include_images else ImageRefMode.PLACEHOLDER,
    )

    return MarkdownExportSummary(
        output_dir=os.fspath(output_dir),
        markdown_path=os.fspath(markdown_path),
        artifacts_dir=os.fspath(artifacts_dir),
    )
