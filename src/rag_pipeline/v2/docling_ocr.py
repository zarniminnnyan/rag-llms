from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import ( 

    PdfPipelineOptions, 
    RapidOcrOptions 
    )
from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption, 
    ImageFormatOption
    )
from pathlib import Path
from typing import Generator
import imagehash 

class V2DocumentProcessor:

    def __init__(self):
        #Configure RapidOCR options
        ocr_options = RapidOcrOptions(
            backend="onnxruntime",
            lang=["en"],
            force_full_page_ocr=True,
        )
        #set pipeline options
        pipeline_options = PdfPipelineOptions(
            ocr_options=ocr_options,
            do_ocr=True,
            do_table_structure=True,
            do_picture_description=False,
            generate_picture_images=True,
            generate_page_images=False,
        )
        #Accept scanned pdfs,png,jpg and scanned images 
        #Then convert it to markdown
        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options
                    ),

                InputFormat.IMAGE: ImageFormatOption(
                    pipeline_options=pipeline_options
                    ),
            }
        )

    def load_documents(
            self,
            docs_path:str,
            file_type:str
            ) ->Generator:
        
        """Load documents as generator for saving memory and efficiency"""
        document_directory = Path(docs_path)

        #check the file
        if not document_directory.exists():
            raise FileNotFoundError(f"{docs_path} does not exist")
        
        #Convert the preferred file type to Docling documents
        for doc_file_path in document_directory.glob(f"**/*.{file_type}"):
            yield doc_file_path

    def convert_documents(
        self,
        docs_path: str,
        file_type: str,
        extract_images: bool = False,
        extracted_path: str = "extracted_images"
        ) -> Generator:
        """
        Convert documents into DoclingDocument objects.
        """

        for doc_file_path in self.load_documents(docs_path, file_type):

            # Extract images if requested
            if extract_images:
                print("Extracting images from documents ...\n")
                self.save_extracted_images(
                    docs_path=docs_path,
                    file_type=file_type,
                    image_saved_path=extracted_path
                )

            # Convert document
            result = self.converter.convert(doc_file_path)

            yield doc_file_path, result.document

    def save_extracted_images(
            self,
            docs_path:str,
            file_type:str,
            image_saved_path:str,
            width_threshold:int=400,
            height_threshold:int=400,
            area_threshold:int=160000,
            similarity_threshold:int=5
            ) -> None:
        """ Save extracted embedded images from documents"""

        #Avoid saving duplicated images
        seen_images=set()

        output_dir = Path(image_saved_path)
        output_dir.mkdir(exist_ok=True)
        
        document_convert_generator= self.convert_documents(
            docs_path,
            file_type
            )

        for idx,(_,result) in enumerate(document_convert_generator):

            print(f"proccessing doc-{idx+1} .... \n")

            for i, picture in enumerate(result.pictures):
                img = picture.get_image(result)

                w,h=img.size 

                # filter image size which satisfies the threshold scores
                if w < width_threshold or h < height_threshold:
                    continue
                
                if w * h < area_threshold:
                    continue

                img_hash = imagehash.phash(img)

                #skip if there is image duplication
                #(for saving tokens when sending it to VLM model)
                is_duplicate = any(
                     img_hash - existing_hash <= similarity_threshold
                     for existing_hash in seen_images
                     )
                
                if is_duplicate:
                     continue
                
                seen_images.add(img_hash)

                img.save(f"{output_dir}/picture_doc_{idx+1}_{i}.png")
                print(f"saved doc_{idx+1} to {output_dir} as picture_doc_{idx+1}_{i}.png...\n")
    
    def to_markdown(
            self,
            docs_path:str,
            markdown_file_path:str,
            file_type:str,
            extract_image:bool=False,
            extracted_path:str="extracted_images"
            ) -> None:

        if extract_image: 
            #save extracted images
            print(f"Extracting images from documents .... \n")
            self.save_extracted_images(
                docs_path,
                file_type,
                image_saved_path=extracted_path
                )

        markdown_files_dir=Path(markdown_file_path)

        # write markdown path 
        markdown_files_dir.mkdir(parents=True, exist_ok=True)

        for idx,(file_path,result) in enumerate(
            self.convert_documents(docs_path,file_type)
            ):
            #filename
            output_file=file_path.stem 

            if not output_file:
                print("cannot extract filename.")
                output_file=f"default{idx+1}"

            markdown=result.export_to_markdown()

            output_path = markdown_files_dir / f"{output_file}.md"
            output_path.write_text(markdown, encoding="utf-8")
            

# if __name__ == "__main__":
#     processor = V2DocumentProcessor()
#     processor.to_markdown(r"../../docs/pdf","./markdown","pdf",extract_image=True)
    