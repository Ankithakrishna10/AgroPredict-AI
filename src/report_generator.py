from io import BytesIO
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


def generate_report(inputs, result, explanation):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    elements = []

    styles = getSampleStyleSheet()

    green = colors.HexColor("#14532d")
    light_green = colors.HexColor("#dcfce7")

    title_style = ParagraphStyle(
        "ReportTitle",
        fontSize=26,
        leading=32,
        textColor=green,
        alignment=1,
        spaceAfter=12
    )

    subtitle_style = ParagraphStyle(
        "Subtitle",
        fontSize=13,
        leading=18,
        alignment=1,
        textColor=colors.grey
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        fontSize=14,
        leading=18,
        textColor=green,
        spaceBefore=15,
        spaceAfter=10
    )

    # Table formatting
    def create_table(data, widths):

        table = Table(
            data,
            colWidths=widths,
            repeatRows=1
        )

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), green),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("ALIGN", (0, 0), (-1, -1), "LEFT"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
            ("TOPPADDING", (0, 0), (-1, -1), 9),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, light_green]),
            ("GRID", (0, 0), (-1, -1),
             0.5, colors.HexColor("#cbd5e1"))
        ]))

        return table

    # Report heading
    elements.append(
        Paragraph("AgroPredict AI", title_style)
    )

    elements.append(
        Paragraph(
            "Intelligent Crop Yield Prediction Report",
            subtitle_style
        )
    )

    elements.append(Spacer(1, 10))

    elements.append(
        Paragraph(
            "Adaptive Neuro-Fuzzy Inference System",
            subtitle_style
        )
    )

    elements.append(Spacer(1, 15))

    elements.append(
        Paragraph(
            "Generated on: " +
            datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
            styles["Normal"]
        )
    )

    # Agricultural information
    elements.append(
        Paragraph(
            "1. Agricultural Information",
            heading_style
        )
    )

    input_data = [
        ["Parameter", "Value"],
        ["Crop", str(inputs["crop"])],
        ["State", str(inputs["state"])],
        ["Season", str(inputs["season"])],
        ["Crop Year", str(inputs["year"])],
        ["Cultivation Area (hectares)", str(inputs["area"])],
        ["Annual Rainfall (mm)", str(inputs["rainfall"])],
        ["Total Fertilizer", str(inputs["fertilizer"])],
        ["Total Pesticide", str(inputs["pesticide"])]
    ]

    elements.append(
        create_table(input_data, [245, 270])
    )

    # Prediction results
    elements.append(
        Paragraph(
            "2. ANFIS Prediction Results",
            heading_style
        )
    )

    result_data = [
        ["Prediction Parameter", "Result"],
        [
            "Estimated Crop Yield",
            f"{result['predicted_yield']:.4f}"
        ],
        [
            "Dominant Fuzzy Rule",
            f"Rule {result['dominant_rule']}"
        ],
        [
            "Rule Activation",
            f"{result['rule_strength']:.2f}%"
        ],
        [
            "Total Fuzzy Rules",
            str(len(result["all_rules"]))
        ]
    ]

    elements.append(
        create_table(result_data, [245, 270])
    )

    # Fuzzy rule analysis
    elements.append(
        Paragraph(
            "3. Top Five Activated Fuzzy Rules",
            heading_style
        )
    )

    rule_data = [
        ["Fuzzy Rule", "Activation (%)"]
    ]

    for _, row in explanation["top_rules"].iterrows():

        rule_data.append([
            str(row["Fuzzy Rule"]),
            f"{row['Activation']:.2f}%"
        ])

    elements.append(
        create_table(rule_data, [245, 270])
    )

    # AI explanation
    elements.append(
        Paragraph(
            "4. Neuro-Fuzzy AI Explanation",
            heading_style
        )
    )

    elements.append(
        Paragraph(
            escape(explanation["explanation"]),
            styles["BodyText"]
        )
    )

    # Important notes
    elements.append(
        Paragraph(
            "5. Important Notes",
            heading_style
        )
    )

    elements.append(
        Paragraph(
            "The predicted yield is expressed in the "
            "original dataset scale for the selected crop. "
            "Fuzzy rule activation represents normalized "
            "rule strength, not prediction confidence. "
            "The prediction is an academic model estimate "
            "and does not guarantee actual agricultural yield.",
            styles["BodyText"]
        )
    )

    if int(inputs["year"]) > 2020:

        elements.append(
            Paragraph(
                "Warning: The selected year is beyond "
                "the historical dataset period. "
                "The prediction may be less reliable.",
                styles["BodyText"]
            )
        )

    elements.append(Spacer(1, 15))

    # Page border and footer
    def page_design(canvas, doc):

        width, height = A4

        canvas.setStrokeColor(green)
        canvas.setLineWidth(1.2)

        canvas.rect(
            20,
            20,
            width - 40,
            height - 40
        )

        canvas.setFont("Helvetica", 9)
        canvas.setFillColor(green)

        canvas.drawCentredString(
            width / 2,
            28,
            f"AgroPredict AI | MCA Academic Project | Page {doc.page}"
        )

    doc.build(
        elements,
        onFirstPage=page_design,
        onLaterPages=page_design
    )

    pdf_data = buffer.getvalue()

    buffer.close()

    return pdf_data