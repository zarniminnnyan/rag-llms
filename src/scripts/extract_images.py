from rag_pipeline.v2.docling_ocr import V2DocumentProcessor
import argparse

document_processor=V2DocumentProcessor()

def configure_params():
    """ Arguments Configurations """
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--doc_type",
        type=str,
        choices=["pdf","png", "jpg"],
        required=True,
        help="Choose document type"
    )

    parser.add_argument(
        "--doc_path",
        type=str,
        required=True,
        help="Choose document path"
    )
    return parser.parse_args()

if __name__=="__main__":
    args=configure_params()
    document_processor.save_extracted_images(
        docs_path=args.doc_path,
        file_type=args.doc_type,
        image_saved_path="../extracted_images"
        )