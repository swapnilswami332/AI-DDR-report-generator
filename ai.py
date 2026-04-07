import pdfplumber
import fitz  # PyMuPDF
import json
import os
from groq import Groq

# 🔑 SET YOUR GROQ API KEY HERE
client = Groq(api_key="YOUR_GROQ_API_KEY")


# ==============================
# STEP 1: Extract Text
# ==============================
def extract_text(pdf_path):
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text += t + "\n"
    return text


# ==============================
# STEP 2: Extract Images
# ==============================
def extract_images(pdf_path, output_folder="images"):
    os.makedirs(output_folder, exist_ok=True)
    doc = fitz.open(pdf_path)

    image_paths = []

    for page_index in range(len(doc)):
        page = doc[page_index]
        for img_index, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            base_image = doc.extract_image(xref)

            image_bytes = base_image["image"]
            filename = f"{output_folder}/img_{page_index}_{img_index}.png"

            with open(filename, "wb") as f:
                f.write(image_bytes)

            image_paths.append(filename)

    return image_paths


# ==============================
# STEP 3: Structure Data using AI
# ==============================
def structure_data(raw_text):
    prompt = f"""
    Extract structured data from this inspection report.

    Return ONLY valid JSON array like:
    [
      {{
        "area": "",
        "issue": "",
        "severity": "",
        "temperature": ""
      }}
    ]

    Rules:
    - Do not invent data
    - If missing → write "Not Available"

    TEXT:
    {raw_text}
    """

    response = client.chat.completions.create(
        model="llama3-70b-8192",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content


# ==============================
# STEP 4: Merge Reports
# ==============================
def merge_data(inspection_data, thermal_data):
    merged = []

    for i in inspection_data:
        matched = False

        for t in thermal_data:
            if i["area"].lower() == t["area"].lower():
                merged.append({
                    "area": i["area"],
                    "issue": i["issue"],
                    "severity": i.get("severity", "Not Available"),
                    "temperature": t.get("temperature", "Not Available")
                })
                matched = True

        if not matched:
            merged.append({
                "area": i["area"],
                "issue": i["issue"],
                "severity": i.get("severity", "Not Available"),
                "temperature": "Not Available"
            })

    return merged


# ==============================
# STEP 5: Generate DDR Report
# ==============================
def generate_ddr(merged_data, images):
    prompt = f"""
    Generate a professional Detailed Diagnostic Report (DDR).

    Include:
    1. Property Issue Summary
    2. Area-wise Observations
    3. Probable Root Cause
    4. Severity Assessment (with reasoning)
    5. Recommended Actions
    6. Additional Notes
    7. Missing or Unclear Information

    Rules:
    - Do NOT invent facts
    - If missing → "Not Available"
    - Mention conflicts clearly
    - Use simple client-friendly language

    Also include images where relevant.

    DATA:
    {merged_data}

    IMAGES:
    {images}
    """

    response = client.chat.completions.create(
        model="llama3-70b-8192",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content


# ==============================
# MAIN PIPELINE
# ==============================
def run_pipeline(inspection_pdf, thermal_pdf):
    print("🔍 Extracting text...")
    inspection_text = extract_text(inspection_pdf)
    thermal_text = extract_text(thermal_pdf)

    print("🖼 Extracting images...")
    images1 = extract_images(inspection_pdf)
    images2 = extract_images(thermal_pdf)

    all_images = images1 + images2

    print("🤖 Structuring data...")
    inspection_json = structure_data(inspection_text)
    thermal_json = structure_data(thermal_text)

    # Convert string → JSON
    try:
        inspection_data = json.loads(inspection_json)
        thermal_data = json.loads(thermal_json)
    except:
        print("❌ JSON parsing failed. Raw output:")
        print(inspection_json)
        return

    print("🔗 Merging data...")
    merged = merge_data(inspection_data, thermal_data)

    print("📄 Generating DDR report...")
    report = generate_ddr(merged, all_images)

    return report


# ==============================
# RUN
# ==============================
if __name__ == "__main__":
    report = run_pipeline("inspection.pdf", "thermal.pdf")

    with open("DDR_Report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    print("\n✅ DDR Report Generated: DDR_Report.txt")