import json
with open("/home/ubuntu/chatbot/aniruddha/vcsai/VisionOCR_Agent/output/project_2361/batch_state.json") as f:
    d = json.load(f)
c = len(d["completed"])
fl = len(d["failed"])
cost = sum(v.get("cost", 0) for v in d["completed"].values())
print(f"Completed: {c}/44, Failed: {fl}, Cost: ${cost:.4f}")
for k, v in d["failed"].items():
    name = k[:55]
    err = v[:60]
    print(f"  FAILED: {name}: {err}")
