import re

from sympy import simplify, sympify
from sympy.core.sympify import SympifyError
from sympy.parsing import sympy_parser as spp
from sympy.polys.polyerrors import PolynomialError
from tokenize import TokenError


RE_SPECIAL = re.compile(r"<\|[^>]+?\|>")
RE_NUMBER = re.compile(r"-?(?:\d+/\d+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")


def get_last_boxed(text):
    boxed_start_idx = text.rfind(r"\boxed")
    if boxed_start_idx == -1:
        return None

    current_idx = boxed_start_idx + len(r"\boxed")
    while current_idx < len(text) and text[current_idx].isspace():
        current_idx += 1

    if current_idx >= len(text) or text[current_idx] != "{":
        return None

    current_idx += 1
    brace_depth = 1
    content_start_idx = current_idx

    while current_idx < len(text) and brace_depth > 0:
        if text[current_idx] == "{":
            brace_depth += 1
        elif text[current_idx] == "}":
            brace_depth -= 1
        current_idx += 1

    if brace_depth != 0:
        return None

    return text[content_start_idx:current_idx - 1]


def extract_final_candidate(text, fallback="number_then_full"):
    if not text:
        return ""

    boxed = get_last_boxed(text=text.strip())
    if boxed:
        return boxed.strip().strip("$ ")

    if fallback in ("number_then_full", "number_only"):
        matches = RE_NUMBER.findall(text)
        if matches:
            return matches[-1]
        if fallback == "number_then_full":
            return text

    return ""


def normalize_text(text):
    if not text:
        return ""

    superscript_map = {
        "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
        "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
        "⁺": "+", "⁻": "-", "⁽": "(", "⁾": ")",
    }

    text = RE_SPECIAL.sub("", text).strip()

    match = re.match(r"^[A-Za-z]\s*[.:]\s*(.+)$", text)
    if match:
        text = match.group(1)

    text = re.sub(r"\^\s*\{\s*\\circ\s*\}", "", text)
    text = re.sub(r"\^\s*\\circ", "", text)
    text = text.replace("°", "")

    match = re.match(r"^\\text\{(?P<x>.+?)\}$", text)
    if match:
        text = match.group("x")

    text = re.sub(r"\\\(|\\\)|\\\[|\\\]", "", text)

    latex_fixes = (
        (r"\\left\s*", ""),
        (r"\\right\s*", ""),
        (r"\\,|\\!|\\;|\\:", ""),
        (r"\\cdot", "*"),
        ("·|×", "*"),
        (r"\\\^\\circ", ""),
        (r"\\dfrac", r"\\frac"),
        (r"\\tfrac", r"\\frac"),
    )
    for pattern, replacement in latex_fixes:
        text = re.sub(pattern, replacement, text)

    def convert_superscripts(value, base=None):
        converted = "".join(
            superscript_map.get(character, character)
            for character in value
        )
        return f"{base}**{converted}" if base is not None else converted

    text = re.sub(
        r"([0-9A-Za-z\)\]\}])([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)",
        lambda match: convert_superscripts(match.group(2), base=match.group(1)),
        text,
    )
    text = convert_superscripts(text)

    text = text.replace(r"\%", "%").replace("$", "").replace("%", "")
    text = re.sub(
        r"\\sqrt\s*\{([^}]*)\}",
        lambda match: f"sqrt({match.group(1)})",
        text,
    )
    text = re.sub(
        r"\\sqrt\s+([^\\\s{}]+)",
        lambda match: f"sqrt({match.group(1)})",
        text,
    )

    text = re.sub(
        r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}",
        lambda match: f"({match.group(1)})/({match.group(2)})",
        text,
    )
    text = re.sub(
        r"\\frac\s+([^\s{}]+)\s+([^\s{}]+)",
        lambda match: f"({match.group(1)})/({match.group(2)})",
        text,
    )

    text = text.replace("^", "**")
    text = re.sub(
        r"(?<=\d)\s+(\d+/\d+)",
        lambda match: "+" + match.group(1),
        text,
    )
    text = re.sub(r"(?<=\d),(?=\d\d\d(\D|$))", "", text)

    return text.replace("{", "").replace("}", "").strip().lower()


def sympy_parser(expr):
    if expr is None or len(expr) > 2000:
        return None

    try:
        return spp.parse_expr(
            expr,
            transformations=(
                *spp.standard_transformations,
                spp.implicit_multiplication_application,
            ),
            evaluate=True,
        )
    except (
        SympifyError,
        SyntaxError,
        TypeError,
        AttributeError,
        IndexError,
        TokenError,
        ValueError,
        PolynomialError,
    ):
        return None


def equality_check(expr_truth, expr_pred):
    if expr_truth == expr_pred:
        return True

    truth = sympy_parser(expr_truth)
    pred = sympy_parser(expr_pred)

    if truth is None or pred is None:
        return False

    try:
        return simplify(sympify(truth - pred)) == 0
    except (SympifyError, TypeError):
        return False


def split_into_parts(text):
    if not text:
        return []

    if text[0] in "[(" and text[-1] in ")]" and "," in text[1:-1]:
        items = [item.strip() for item in text[1:-1].split(",")]
        if (text[0] == "(") != (text[-1] == ")"):
            # Half-open interval: which end is closed is part of the answer
            return [text[0], *items, text[-1]]
        return items

    return [text]


def grade_answer(pred_text, gt_text):
    if pred_text is None or gt_text is None:
        return False

    pred_parts = split_into_parts(normalize_text(pred_text))
    gt_parts = split_into_parts(normalize_text(gt_text))

    if not pred_parts or not gt_parts:
        return False

    if len(pred_parts) != len(gt_parts):
        return False

    return all(
        equality_check(gt, pred)
        for gt, pred in zip(gt_parts, pred_parts)
    )
