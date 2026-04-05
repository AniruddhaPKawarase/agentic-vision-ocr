import os
import sys
import io
import json
import boto3
import logging
import re
from pymongo import MongoClient
from openai import OpenAI

# ---------- Force stdout/stderr UTF-8 ----------
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# -------------------------------
# Logging Settings
# -------------------------------
logging.getLogger("openai").setLevel(logging.ERROR)

# -------------------------------
# MongoDB Settings
# -------------------------------
MONGO_URI = (
    "mongodb+srv://sagars:6yL7uXLV2i2r4Jtt@cluster0.tghwq0t.mongodb.net/"
    "iField?retryWrites=true&w=majority&appName=Cluster0"
)
MONGO_DB = "iField"
MONGO_COLLECTION = "drawing"

mongo_client = MongoClient(
    MONGO_URI,
    connectTimeoutMS=60000,
    socketTimeoutMS=60000,
    serverSelectionTimeoutMS=60000
)
collection = mongo_client[MONGO_DB][MONGO_COLLECTION]

# -------------------------------
# AWS S3 Settings
# -------------------------------
AWS_REGION = "us-east-1"
S3_BUCKET_NAME = "ifieldsmart"

s3_client = boto3.client("s3", region_name=AWS_REGION)

# -------------------------------
# OpenAI Client Setup
# -------------------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
client = OpenAI(api_key=OPENAI_API_KEY)

# -------------------------------
# AI-based Meaningful Text Filter
# -------------------------------
def is_meaningful(text: str) -> bool:
    text = text.strip()
    if not text:
        return False

    prompt = f"""
You are a construction document assistant.
Decide if the following text is meaningful for construction trades or scope of work.
Exclude irrelevant entries such as:
- Sheet titles, drawing numbers, or scales (e.g., "SHEET A1", "SCALE 1:50")
- Pure numeric values, percentages, or measurements only (e.g., "90%", "1200mm")
- Generic administrative text (e.g., "Construction Documents", "Issued for Review")

Keep entries that describe actionable construction work, materials, or trades.

Text: "{text}"

Answer ONLY with "TRUE" if it is meaningful and construction-relevant, or "FALSE" if it is irrelevant.
"""

    try:
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=10
        )
        ai_decision = response.choices[0].message.content.strip().upper()
        return ai_decision == "TRUE"
    except Exception as e:
        print(f" ?? AI filter failed for text: {text} | Error: {e}")
        return False

# -------------------------------
# Deduplicate and filter OCR text
# -------------------------------
def filter_ocr_texts(texts: list) -> list:
    seen = set()
    meaningful_texts = []

    for t in texts:
        t_clean = t.strip()
        if not t_clean or t_clean.lower() in seen:
            continue
        if is_meaningful(t_clean):
            meaningful_texts.append(t_clean)
            seen.add(t_clean.lower())

    return meaningful_texts

# -------------------------------
# Trade Classification with GPT-4.1-mini
# -------------------------------
def assign_trade_gpt(text: str):
    if not text.strip():
        return None

    text = re.sub(r"[-\n\r]+", " ", text).strip()

    prompt = f"""
You are a construction assistant.
Classify the text into its trade(s).

Rules:
- Use the actual trade name if it is a field trade that installs/works onsite (e.g., Concrete, Carpentry, Electrical, Plumbing, HVAC, Roofing, Drywall, Painting, Flooring, Welding, Excavation, etc).
- If it is not a field trade (admin, design, permitting, testing, documentation, management, etc), return "Specialty Trade".
- Also provide CSI Division for each trade as (e.g XX - DivisionName1, XX - DivisionName2)
- *Do NOT repeat the same trade or CSI division multiple times. Return each trade only once even if the text mentions it many times.*

Text: "{text}"

Respond ONLY in JSON with this format:
{{
  "trades": {{"0": "TradeName1","1": "TradeName2"}},
  "csi_division": {{"0": "XX - DivisionName1","1": "XX - DivisionName2"}}
}}
"""
    try:
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=200
        )
        raw_output = response.choices[0].message.content.strip()
        try:
            parsed = json.loads(raw_output)
            return parsed if parsed else None
        except Exception:
            match = re.search(r"\{.*\}", raw_output, re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group())
                    return parsed
                except Exception:
                    print("? Invalid JSON after repair")
                    return None
            print("? Invalid JSON from GPT:", raw_output)
            return None
    except Exception as e:
        print(f" GPT classification failed: {e}")
        return None

# -------------------------------
# Process Each Drawing Document
# -------------------------------
def process_drawing(doc: dict):
    ocr_texts = doc.get("text", "")
    if not ocr_texts:
        print(f" No text found for document _id {doc['_id']}")
        return

    if isinstance(ocr_texts, str):
        ocr_texts = [line.strip() for line in ocr_texts.splitlines() if line.strip()]

    filtered_texts = filter_ocr_texts(ocr_texts)
    if not filtered_texts:
        print(f" No meaningful texts found for document _id {doc['_id']}")
        return

    combined_trades = {}
    combined_csi = {}

    for idx, txt in enumerate(filtered_texts):
        classification = assign_trade_gpt(txt)
        if classification:
            trades = classification.get("trades", {})
            csi = classification.get("csi_division", {})
            offset = len(combined_trades)
            for k, v in trades.items():
                combined_trades[str(int(k)+offset)] = v
            for k, v in csi.items():
                combined_csi[str(int(k)+offset)] = v

    main_trade = combined_trades.get("0") if combined_trades else None

    trade_entry = {
        "trade": main_trade,
        "trades": combined_trades,
        "csi_division": combined_csi,
        "tradeProcessed": True
    }

    print(f" Classified text for document _id {doc['_id']}: {trade_entry}")

    update_ops = {"$set": trade_entry}
    update_result = collection.update_one({"_id": doc["_id"]}, update_ops)
    if update_result.matched_count == 0:
        print(f" Document _id {doc['_id']} not found.")
    else:
        print(f" ? Updated trades & CSI divisions for document _id {doc['_id']}")

# -------------------------------
# Main Execution
# -------------------------------
def process_trades_for_set(project_id: int, set_id: int):
    """
    Process all drawings for a given project and set.
    Can be used manually or integrated into OCR auto-trigger.
    """
    count = 0
    docs = collection.find(
        {
            "projectId": project_id,
            "setId": set_id,
            "ocrJsonS3Path": {"$exists": True, "$ne": None}
        },
        batch_size=10
    )

    for doc in docs:
        print(f"\n Processing document _id: {doc['_id']} | drawingId: {doc['drawingId']} | file: {doc['ocrJsonS3Path']}")
        process_drawing(doc)
        count += 1

    if count == 0:
        print(f" No drawings/files found for projectId {project_id} with setId {set_id}.")
    else:
        print(f" Completed processing {count} documents/files for projectId {project_id} with setId {set_id}.")