#!/usr/bin/env python3
"""
Script to create a sample PDF document for testing the AI pipeline.
This creates a PDF about AI and Machine Learning topics.
"""

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
import os


def create_sample_pdf():
    """Create a sample PDF document about AI and Machine Learning."""
    
    # Ensure data directory exists
    os.makedirs("data", exist_ok=True)
    
    # Create PDF
    pdf_path = "data/sample_document.pdf"
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=letter,
        rightMargin=72,
        leftMargin=72,
        topMargin=72,
        bottomMargin=18,
    )
    
    # Container for the 'Flowable' objects
    elements = []
    
    # Define styles
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name='Justify',
        alignment=TA_JUSTIFY,
        fontSize=11,
        leading=14
    ))
    styles.add(ParagraphStyle(
        name='CustomTitle',
        parent=styles['Heading1'],
        fontSize=18,
        alignment=TA_CENTER,
        spaceAfter=30
    ))
    
    # Read content from text file
    with open("data/sample_document.txt", "r") as f:
        content = f.read()
    
    # Split content into sections
    sections = content.split('\n\n')
    
    for i, section in enumerate(sections):
        if not section.strip():
            continue
            
        # First section is the title
        if i == 0:
            title = Paragraph(section.strip(), styles['CustomTitle'])
            elements.append(title)
            elements.append(Spacer(1, 0.2 * inch))
        # Section headers (shorter lines that aren't the title)
        elif len(section.strip()) < 100 and not section.strip().startswith('-'):
            header = Paragraph(section.strip(), styles['Heading2'])
            elements.append(header)
            elements.append(Spacer(1, 0.1 * inch))
        # Regular paragraphs
        else:
            para = Paragraph(section.strip(), styles['Justify'])
            elements.append(para)
            elements.append(Spacer(1, 0.15 * inch))
    
    # Build PDF
    doc.build(elements)
    print(f"✓ Sample PDF created successfully at: {pdf_path}")
    print(f"  File size: {os.path.getsize(pdf_path) / 1024:.2f} KB")


if __name__ == "__main__":
    create_sample_pdf()
