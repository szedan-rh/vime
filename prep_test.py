import json

with open("/mnt/weka/aoshen/data/dapo-math-17k-hf/dapo-math-17k.jsonl") as f:
    lines = [json.loads(l) for l in f]

for i in range(3):
    msgs = lines[i]["prompt"]
    r = msgs[0]["role"]
    c = msgs[0]["content"]
    print(f"Prompt {i}: role={r}, len={len(c)} chars")
    print(f"  Preview: {c[:100]}...")

req = {
    "model": "/mnt/weka/models/GLM-5.2-FP8",
    "messages": lines[0]["prompt"],
    "max_tokens": 500,
    "temperature": 1.0,
}
with open("/tmp/test_chat.json", "w") as f:
    json.dump(req, f)
print("Saved /tmp/test_chat.json")
