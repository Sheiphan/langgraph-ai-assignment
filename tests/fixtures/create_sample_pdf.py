"""
Script to create a sample PDF for testing document processing.
"""

from pypdf import PdfWriter
from pypdf.generic import RectangleObject

# Create a simple PDF with text content
writer = PdfWriter()

# Add first page with some text
page1 = writer.add_blank_page(width=612, height=792)
# Note: pypdf doesn't support adding text directly, so we'll create a minimal PDF
# For testing, we'll use a different approach in the test file

# For now, just create a blank PDF structure
writer.add_blank_page(width=612, height=792)
writer.add_blank_page(width=612, height=792)

with open("tests/fixtures/sample.pdf", "wb") as f:
    writer.write(f)

print("Created sample.pdf")
