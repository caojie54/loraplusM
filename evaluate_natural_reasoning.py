"""Evaluate NaturalReasoning benchmark predictions."""

import argparse
import json
import os
import re
from fractions import Fraction


MC_BENCHMARKS = {
    "gpqa_diamond": set("ABCD"),
    "mmlu_pro": set("ABCDEFGHIJ"),
    "mmlu_pro_500": set("ABCDEFGHIJ"),
}


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


# Treat "is" as a whole word. In particular, I is a valid MMLU-Pro option.
ANSWER_MARKER = re.compile(
    r"\b(?:(?:final|the|correct|best|my)\s+|(?<!\w ))answer\b(?:\*\*)?"
    r"(?:\s+is\b\s*[:：=]?|\s*[:：=]|\s+(?=[(*\[<]?[A-J]\b))\s*",
    re.IGNORECASE,
)
BOX_MARKER = re.compile(r"\\(?:boxed|fbox)\s*\{")
TEX_TEXT = re.compile(r"\\(?:text|textbf|mathrm|mathbf|mbox)\s*\{([^{}]*)\}")


def extract_boxed(text):
    """Read the last box, including nested TeX groups. Reject truncated boxes."""
    boxes = list(BOX_MARKER.finditer(text))
    if not boxes:
        return ""
    start = boxes[-1].end()
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{" and text[i - 1] != "\\":
            depth += 1
        elif text[i] == "}" and text[i - 1] != "\\":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
    return ""


def final_answer(text):
    """Return the last declared answer, or None when no declaration exists."""
    markers = list(ANSWER_MARKER.finditer(text))
    tail = text[markers[-1].end():] if markers else text
    if BOX_MARKER.search(tail):
        return extract_boxed(tail)
    if markers:
        return tail.split("\n", 1)[0].strip()
    return None


def unformat(text):
    text = re.sub(r"</?(?:b|strong)>", "", text, flags=re.I)
    text = re.sub(r"\\[\[\]()]", "", text)
    text = TEX_TEXT.sub(r"\1", text.strip().strip("*`$").strip())
    return text.strip().rstrip(".。").strip("*`$").strip()


def choice_letter(value):
    """Recognize a label or a labeled option, never an arbitrary word initial."""
    value = value.replace("**", "")
    value = re.sub(r"^(?:option|choice|<letter>)\s*[:：]?\s+", "", unformat(value), flags=re.I)
    match = re.match(
        r"^(?:\(([A-J])\)|\[([A-J])\]|<([A-J])>|([A-J]))"
        r"(?=$|[.:：、)\n]|,\s+(?:which|as|because)\b|\s+(?:\(|because\b|is\s+correct\b))", value, re.I,
    )
    if match:
        return next(g for g in match.groups() if g).upper()
    return ""


def extract_letter(text, valid_letters, choices=None):
    text = (text or "").strip()
    if not text:
        return ""
    if choices is not None:
        valid_letters = set(valid_letters).intersection("ABCDEFGHIJ"[:len(choices)])

    value = final_answer(text)
    last_line = text.rsplit("\n", 1)[-1].strip().lstrip("#").strip()
    # A standalone last line can correct an earlier answer. Do not scan the
    # body for "(A)" or "A", which often occur in option lists and reasoning.
    if re.fullmatch(r"[A-J]|\([A-J]\)|\[[A-J]\]|<[A-J]>", unformat(last_line), re.I):
        value = last_line
    elif value is None:
        if len(re.findall(r"(?m)^\s*\(?[A-J][.)]\s+", text)) > 1:
            return ""
        conclusion = re.search(r"\b(?:option|choice)\s+([A-J])\s+is\s+correct[.!]?$", text, re.I)
        value = conclusion[1] if conclusion else re.sub(r"^#+\s*(?:response:\s*)?", "", text, flags=re.I)

    letter = choice_letter(value)
    if letter in valid_letters:
        return letter
    if not choices or not value:
        return ""

    # Some models box the answer text instead of its label. Match all options
    # without consulting the key. GPQA includes duplicate option texts.
    def option_text(s):
        return " ".join(unformat(str(s)).split())

    target = option_text(value)
    matches = [chr(65 + i) for i, option in enumerate(choices) if option_text(option) == target]
    return matches[0] if target and len(matches) == 1 and matches[0] in valid_letters else ""


def normalize_math(text):
    text = str(text if text is not None else "").strip()
    if not text:
        return ""
    value = final_answer(text)
    # Explanations such as "the answer is derived from ..." can follow
    # a boxed result. Only a later explicit math expression supersedes it.
    if value and re.match(r"[A-Za-z]{2,}\s", value) and BOX_MARKER.search(text):
        value = extract_boxed(text)
    text = unformat(value if value is not None else text.splitlines()[-1])
    text = re.sub(r"\\(?:left|right)\b|\\[!,;: ]", "", text)
    text = text.replace("−", "-").replace(r"\$", "").replace("$", "")
    text = re.sub(r"\\[dt]frac", r"\\frac", text)
    # TeX permits single token arguments, e.g. \frac43 and \sqrt2.
    text = re.sub(
        r"\\frac\s*(\d|\{[^{}]+\})\s*(\d|\{[^{}]+\})",
        lambda m: r"\frac{%s}{%s}" % (m[1].strip("{}"), m[2].strip("{}")),
        text,
    )
    text = re.sub(r"\\sqrt\s*(\d)", r"\\sqrt{\1}", text)
    text = re.sub(r"(?:\^\s*(?:\\circ|\{\\circ\})|°|degrees?)$", "", text)
    text = re.sub(r"\s+", "", text)
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
        text = text.replace(",", "")
    if re.fullmatch(r"\([A-E]\)", text):
        return text[1]
    return text


def scalar(value):
    """Compare exact rational numbers without evaluating model-generated code."""
    value = re.sub(r"^([+-]?)\\frac\{(-?\d+)\}\{(\d+)\}$", r"\1\2/\3", value)
    if len(value) <= 128 and re.fullmatch(r"[+-]?(?:\d+(?:/\d+|\.\d+)?|\.\d+)", value):
        try:
            return Fraction(value)
        except ZeroDivisionError:
            return None
    return None


def math_equal(pred, label):
    if not pred or not label:
        return False
    if pred == label:
        return True
    # Compare ordered coordinates component by component, preserving
    # parentheses and interval endpoints.
    if pred[0] in "([" and pred[0] == label[0] and pred[-1] == label[-1] and pred[-1] in ")]":
        left = pred[1:-1].split(",")
        right = label[1:-1].split(",")
        return len(left) == len(right) and all(
            a == b or (scalar(a) is not None and scalar(a) == scalar(b))
            for a, b in zip(left, right)
        )
    if re.fullmatch(r"[a-zA-Z]=[^=]+", label) and "=" not in pred:
        label = label[2:]
    elif re.fullmatch(r"[a-zA-Z]=[^=]+", pred) and "=" not in label:
        pred = pred[2:]
    # A few gold answers include the unit already specified by the question.
    if scalar(pred) is not None:
        label = re.sub(r"(?:cents|cm\^2|inches\^2)$", "", label)
    number = scalar(label)
    return number is not None and scalar(pred) == number


def evaluate_multiple_choice(benchmark, rows):
    valid_letters = MC_BENCHMARKS[benchmark]
    checked = []
    correct = 0
    for row in rows:
        pred = extract_letter(row.get("response", ""), valid_letters, row.get("choices"))
        label = str(row.get("answer", "")).strip().upper()
        flag = bool(pred) and pred == label
        correct += int(flag)
        new_row = row.copy()
        new_row["pred"] = pred
        new_row["flag"] = flag
        checked.append(new_row)
    return correct / len(rows) if rows else 0.0, checked


def evaluate_math(rows):
    checked = []
    correct = 0
    for row in rows:
        pred = normalize_math(row.get("response", ""))
        label = normalize_math(row.get("answer", ""))
        flag = math_equal(pred, label)
        correct += int(flag)
        new_row = row.copy()
        new_row["pred"] = pred
        new_row["normalized_answer"] = label
        new_row["flag"] = flag
        checked.append(new_row)
    return correct / len(rows) if rows else 0.0, checked


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate NaturalReasoning benchmark predictions.")
    parser.add_argument("--prediction_dir", type=str, required=True)
    parser.add_argument("--benchmarks", nargs="+", default=["gpqa_diamond", "math_500", "mmlu_pro_500"])
    return parser.parse_args()


def main():
    args = parse_args()
    results = {}
    for benchmark in args.benchmarks:
        path = os.path.join(args.prediction_dir, f"{benchmark}_responses.jsonl")
        rows = read_jsonl(path)
        if benchmark in MC_BENCHMARKS:
            acc, checked = evaluate_multiple_choice(benchmark, rows)
        elif benchmark == "math_500":
            acc, checked = evaluate_math(rows)
        else:
            raise ValueError(f"Unsupported benchmark: {benchmark}")
        results[benchmark] = acc
        write_jsonl(os.path.join(args.prediction_dir, f"{benchmark}_predict_checkanswer.jsonl"), checked)
        print(f"{benchmark}: accuracy {acc:.6f}")

    results["average"] = sum(results.values()) / len(results) if results else 0.0
    results["prediction_dir"] = args.prediction_dir
    score_path = os.path.join(os.path.dirname(args.prediction_dir), "natural_reasoning_acc_score.jsonl")
    with open(score_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(results, ensure_ascii=False) + "\n")
    print(f"acc:{results}")


if __name__ == "__main__":
    main()
