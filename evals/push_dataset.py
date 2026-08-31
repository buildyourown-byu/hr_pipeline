"""Mirror golden/golden.jsonl into a LangSmith dataset so langsmith.evaluate()
can score versioned eval runs with per-case diffs between commits.
Requires LANGCHAIN_API_KEY. Usage: python evals/push_dataset.py [--name hr-golden-v1]"""
import argparse, json, sys
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", default="hr-golden-v1")
    a = ap.parse_args()
    try:
        from langsmith import Client
    except ImportError:
        sys.exit("pip install langsmith")
    client = Client()
    ds = client.create_dataset(a.name, description="hr_pipeline golden set")
    path = Path(__file__).resolve().parent.parent / "golden" / "golden.jsonl"
    n = 0
    for line in open(path):
        if not line.strip(): continue
        c = json.loads(line)
        client.create_example(dataset_id=ds.id, inputs={"kind": c["kind"], **c["inputs"]},
                              outputs={"expected": c["expected"]}, metadata={"note": c.get("note", "")})
        n += 1
    print(f"pushed {n} examples to LangSmith dataset '{a.name}'")

if __name__ == "__main__":
    main()
