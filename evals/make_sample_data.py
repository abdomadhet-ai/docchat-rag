"""Generate the small, fictional evaluation corpus in evals/data/.

Target documents (the questions are answered from these), covering every loader path:
  * northwind_handbook.pdf  — English, 4 pages; page 4 is a scanned image (exercises OCR)
  * sahab_product_guide.docx — Arabic (MSA), 3 pages separated by page breaks
  * project_falcon_notes.txt — English meeting notes, 2 pages separated by form feeds

Hard negatives (same topics, different companies and numbers) so retrieval and reranking are
actually tested, not just "return every chunk":
  * contoso_hr_policies.txt   — another company's leave / travel / remote-work rules
  * ghaima_storage_faq.docx   — another Arabic cloud-storage product with different prices
  * northwind_monthly_reports_2025.pdf — 12 pages, ~30k chars; also exercises map-reduce summaries

All companies, products and numbers are invented for testing.
Run:  python evals/make_sample_data.py
"""

from __future__ import annotations

import io
from pathlib import Path

import docx
import pymupdf
from PIL import Image, ImageDraw, ImageFont

DATA_DIR = Path(__file__).resolve().parent / "data"

HANDBOOK_PAGES = [
    """Northwind Analytics - Employee Handbook (2026 edition)

1. Annual Leave
Full-time employees receive 24 days of paid annual leave per calendar year. Leave accrues monthly at a rate of 2 days per month. Up to 5 unused days may be carried over into the next year; any remaining balance expires on March 31.

Leave requests longer than 3 consecutive working days must be submitted through the HR portal at least 10 working days in advance and approved by the direct manager.

2. Sick Leave
Employees are entitled to 12 days of paid sick leave per year. A medical certificate is required for any absence longer than 2 consecutive days.""",
    """3. Remote Work Policy
Employees may work remotely up to 3 days per week after completing their probation period of 90 days. Remote days must be agreed with the team lead and recorded in the shared team calendar.

The company provides a one-time home office allowance of 600 USD, which can be used for a desk, a chair or a monitor. Receipts must be submitted within 30 days of purchase.

Core collaboration hours are 11:00 to 15:00 Cairo time, during which all employees must be reachable on the company chat.""",
    """4. Travel and Expenses
Business travel must be approved in advance by the department director. Economy class is mandatory for flights shorter than 6 hours; business class may be approved for longer flights.

The daily meal allowance during business travel is 45 USD domestically and 70 USD internationally. Expense reports must be filed within 14 days after returning from the trip, otherwise reimbursement may be delayed to the next payroll cycle.""",
]

# Page 4 is rendered as an image so the PDF has no text layer there -> OCR path.
HANDBOOK_SCANNED_PAGE = [
    "5. Equipment Return",
    "When leaving the company, employees must return",
    "their laptop and access badge within 5 working days.",
    "A replacement fee of 350 USD applies to any",
    "badge or charger that is not returned.",
]

SAHAB_PAGES = [
    [
        "دليل منصة سحاب للتخزين السحابي",
        "منصة سحاب هي خدمة تخزين سحابي للشركات الصغيرة والمتوسطة، أطلقتها شركة أفق الرقمية في عام 2024. "
        "تتيح المنصة رفع الملفات ومشاركتها ومزامنتها بين الأجهزة بشكل آمن.",
        "تعتمد المنصة تشفيرًا من نوع AES-256 للملفات المخزنة، وتحتفظ بنسخ احتياطية يومية في مركزي بيانات منفصلين.",
    ],
    [
        "الباقات والأسعار",
        "الباقة الأساسية مجانية وتوفر مساحة 15 جيجابايت لمستخدم واحد.",
        "باقة الأعمال سعرها 120 جنيهًا مصريًا شهريًا لكل مستخدم، وتوفر مساحة 2 تيرابايت ومشاركة الملفات مع العملاء.",
        "باقة المؤسسات تُسعَّر حسب الطلب، وتشمل مدير حساب مخصصًا واتفاقية مستوى خدمة بنسبة توفر 99.9%.",
        "يحصل العملاء الذين يختارون الدفع السنوي على خصم بنسبة 20% على باقة الأعمال.",
    ],
    [
        "الدعم الفني وسياسة الاسترجاع",
        "يتوفر الدعم الفني عبر المحادثة المباشرة من الأحد إلى الخميس من الساعة 9 صباحًا حتى 6 مساءً بتوقيت القاهرة.",
        "يمكن للعملاء طلب استرداد كامل المبلغ خلال 14 يومًا من تاريخ الاشتراك إذا لم يتجاوز استخدامهم 5 جيجابايت.",
        "عند حذف ملف، يبقى في سلة المحذوفات لمدة 30 يومًا قبل حذفه نهائيًا.",
    ],
]

FALCON_NOTES = """Project Falcon — Steering Committee Meeting Notes
Date: 2026-09-14
Attendees: Mona Adel (PM), Karim Fathy (Engineering), Sara Lotfy (Design), Omar Nabil (QA)

Summary
The team reviewed progress on the mobile banking app redesign. The beta release was moved from October 1 to October 20 because the payment gateway integration needs an additional security audit.

Decisions
1. The security audit will be performed by an external firm, with a budget of 8,000 USD.
2. Dark mode is postponed to version 2.1.
3. Weekly demos will take place every Wednesday at 2 PM.
\fAction Items
- Karim will finish the payment gateway integration by October 5.
- Sara will deliver the final onboarding screens by September 25.
- Omar will prepare a regression test plan covering 120 test cases.

Risks
The main risk is the dependency on the bank's API sandbox, which has had two outages this month. Mona will escalate the issue to the bank's technical account manager.

Next meeting: 2026-09-28.
"""


def make_handbook(path: Path) -> None:
    doc = pymupdf.open()
    for text in HANDBOOK_PAGES:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(60, 60, 540, 780), text, fontsize=11, fontname="helv")

    img = Image.new("RGB", (1700, 2200), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=52)
    for i, line in enumerate(HANDBOOK_SCANNED_PAGE):
        draw.text((140, 200 + i * 90), line, fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    page = doc.new_page()
    page.insert_image(page.rect, stream=buf.getvalue())

    doc.save(path)
    doc.close()


def make_product_guide(path: Path) -> None:
    document = docx.Document()
    for i, paragraphs in enumerate(SAHAB_PAGES):
        heading, *body = paragraphs
        document.add_heading(heading, level=1)
        for text in body:
            document.add_paragraph(text)
        if i < len(SAHAB_PAGES) - 1:
            document.add_page_break()
    document.save(path)


CONTOSO_POLICIES = """Contoso Retail Group - Human Resources Policies

Annual leave. Employees of Contoso Retail receive 21 days of paid annual leave. Up to 8 unused days may be carried into the following year and must be used before June 30.

Sick leave. Contoso grants 10 paid sick days per year; a doctor's note is required after 3 consecutive days of absence.

Remote work. Store-support staff may work from home 2 days per week once they have completed 6 months of service. Store employees are not eligible for remote work.

Travel. The Contoso meal allowance is 55 USD per day for domestic trips and 90 USD per day for international trips. Expense claims must be submitted within 30 days.

Leaving the company. Departing Contoso employees return their equipment on their last working day. A fee of 200 USD is charged for each missing access card.
"""

GHAIMA_PAGES = [
    [
        "الأسئلة الشائعة عن منصة غيمة",
        "منصة غيمة خدمة تخزين سحابي تقدمها شركة سما للحلول، وتستهدف الأفراد والمستقلين.",
        "تحتفظ غيمة بالملفات المحذوفة لمدة 60 يومًا، ويمكن استعادتها من صفحة الملفات المحذوفة.",
    ],
    [
        "الأسعار في غيمة",
        "باقة غيمة الشخصية بسعر 45 جنيهًا شهريًا وتوفر مساحة 500 جيجابايت.",
        "باقة غيمة الاحترافية بسعر 200 جنيه شهريًا لكل مستخدم وتوفر مساحة 5 تيرابايت.",
        "عند الاشتراك السنوي يحصل العميل على خصم 15% على جميع الباقات.",
        "يتوفر الدعم الفني لعملاء غيمة على مدار الساعة طوال أيام الأسبوع عبر البريد الإلكتروني.",
    ],
]

_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
           "September", "October", "November", "December"]
_PRODUCTS = ["Insight Dashboards", "DataPipe ETL", "Forecast Studio"]
_REGIONS = ["Cairo", "Alexandria", "Riyadh", "Dubai"]


def monthly_report(i: int) -> str:
    month = _MONTHS[i]
    revenue = 410 + 37 * i + (i % 3) * 18
    churn = 2.1 + (i % 4) * 0.3
    hires = 3 + (i * 7) % 6
    tickets = 820 + 45 * i - (i % 2) * 60
    nps = 38 + (i * 5) % 17
    product = _PRODUCTS[i % 3]
    region = _REGIONS[i % 4]
    paragraphs = [
        f"Northwind Analytics - Monthly Operations Report, {month} 2025",
        f"Executive overview. Revenue for {month} reached {revenue} thousand USD, "
        f"{'up' if i % 4 else 'roughly flat'} compared with the previous month. Customer churn was {churn:.1f} percent, "
        f"and the net promoter score settled at {nps}. The leadership team highlighted {product} as the main growth driver this month, "
        f"while the {region} office delivered the largest share of new contracts.",
        f"Sales and customers. The sales team closed {12 + i} new enterprise deals and {30 + 2 * i} small-business subscriptions. "
        f"Average contract value was {18 + i % 5} thousand USD. Two renewals were delayed because of budget reviews on the customer side, "
        f"and account managers scheduled follow-up workshops for the next quarter. Pipeline coverage for the coming quarter stands at "
        f"{2.4 + (i % 5) * 0.2:.1f} times the target.",
        f"Product and engineering. Engineering shipped {4 + i % 4} releases of {product}, including performance work that reduced "
        f"median query time by {8 + i % 9} percent. The platform team migrated {10 + 3 * i} customer workspaces to the new storage "
        f"layer without downtime. Technical debt work focused on test coverage, which rose to {61 + i} percent of the codebase.",
        f"Support. The support desk handled {tickets} tickets with a median first-response time of {2 + i % 3} hours. "
        f"The most common topics were data connectors, user permissions and report scheduling. Customer satisfaction for "
        f"resolved tickets was {88 + i % 8} percent.",
        f"People. The company welcomed {hires} new employees in {month}, mostly in engineering and customer success. "
        f"Voluntary attrition was {1 + i % 3} employees. Training hours averaged {6 + i % 4} hours per employee, with a focus on "
        f"security awareness and data privacy.",
        f"Finance. Operating expenses for {month} totalled {290 + 21 * i} thousand USD, of which cloud infrastructure accounted for "
        f"{22 + i % 6} percent and salaries for {58 - i % 5} percent. Gross margin was {64 + i % 7} percent. Cash collection improved "
        f"after the finance team introduced automated invoice reminders, and days sales outstanding fell to {41 - i % 6} days.",
        f"Risks and next steps. The main risks for the coming month are hiring speed in the {region} office and the dependency on a "
        f"single cloud region for {product}. Management agreed to review the disaster-recovery plan and to report progress at the "
        f"next monthly meeting.",
    ]
    return "\n\n".join(paragraphs)


def make_text_pdf(path: Path, pages: list[str]) -> None:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=10, fontname="helv")
    doc.save(path)
    doc.close()


def make_docx(path: Path, pages: list[list[str]]) -> None:
    document = docx.Document()
    for i, paragraphs in enumerate(pages):
        heading, *body = paragraphs
        document.add_heading(heading, level=1)
        for text in body:
            document.add_paragraph(text)
        if i < len(pages) - 1:
            document.add_page_break()
    document.save(path)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    make_handbook(DATA_DIR / "northwind_handbook.pdf")
    make_product_guide(DATA_DIR / "sahab_product_guide.docx")
    (DATA_DIR / "project_falcon_notes.txt").write_text(FALCON_NOTES, encoding="utf-8")
    # Hard negatives
    (DATA_DIR / "contoso_hr_policies.txt").write_text(CONTOSO_POLICIES, encoding="utf-8")
    make_docx(DATA_DIR / "ghaima_storage_faq.docx", GHAIMA_PAGES)
    make_text_pdf(DATA_DIR / "northwind_monthly_reports_2025.pdf", [monthly_report(i) for i in range(12)])
    print(f"Sample documents written to {DATA_DIR}")


if __name__ == "__main__":
    main()
