"""Copy a Qwen3 model directory and replace its chat template by one that always keeps the <think> block.

verl formats SFT conversations message by message. The stock template then treats the assistant message as an
earlier turn and removes its reasoning, so the model would be trained on the final answers only.
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = a.model
    if not os.path.isdir(src):
        from huggingface_hub import snapshot_download
        src = snapshot_download(a.model)
    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(src):
        if f in ("tokenizer_config.json", "chat_template.jinja") or os.path.isdir(os.path.join(src, f)):
            continue
        link = os.path.join(a.out, f)
        if not os.path.lexists(link):
            os.symlink(os.path.realpath(os.path.join(src, f)), link)
    cfg = json.load(open(os.path.join(src, "tokenizer_config.json"), encoding="utf-8"))
    cfg["chat_template"] = open(os.path.join(HERE, "qwen3_keep_think.jinja"), encoding="utf-8").read()
    json.dump(cfg, open(os.path.join(a.out, "tokenizer_config.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.out)
    text = tok.apply_chat_template([{"role": "assistant", "content": "<think>\nkeep me\n</think>\n\nanswer"}], tokenize=False)
    assert "keep me" in text, "the template still drops the reasoning"
    print("model with the keep-think template:", a.out)


if __name__ == "__main__":
    main()
