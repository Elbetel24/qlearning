#!/usr/bin/env python3
"""Preprocessing for Amharic -> English MT (models M1-M5).

    pip install sacremoses sentencepiece
    python preprocessing.py --am Amharic.txt --en English.txt --out data

TODO (REMINDER - section 6.2): add the dataset details before submitting.
    Dataset name    :
    Authors         :
    Source / URL    :
    Domains         :
    License         :
    Citation        :

Outputs in --out:
    clean/{train,val,test}.{am,en}   plain text  -> M4, M5 (use the NLLB tokenizer,
                                     src_lang="amh_Ethi", tgt_lang="eng_Latn")
    smt/{split}.{am,en}              word tokens -> M1
    spm/{am,en}.model, {split}.{am,en}  subwords -> M2, M3
    alignment_report.txt             lines around each alignment break (check it!)
    stats.json                       counts to report in sections 6.2-6.4

Amharic character normalization (linguistic justification):
    Several Ethiopic letter series stood for distinct sounds in Ge'ez but are
    pronounced alike in modern Amharic, so writers use them interchangeably.
    Merging them reduces spelling variants and data sparsity. Limitation: a few
    word pairs are distinguished only by these letters and become identical.
    Only the Amharic source is changed, so English references are untouched.
"""
import argparse
import json
import math
import random
import re
import unicodedata
from pathlib import Path

# ---------------------------------------------------------------- normalization

def _build_homophone_table():
    table = {}

    def series(src, dst, n):
        for i in range(n):
            table[src + i] = dst + i

    series(0x1210, 0x1200, 7)   # ሐ -> ሀ
    series(0x1280, 0x1200, 7)   # ኀ -> ሀ
    series(0x1220, 0x1230, 8)   # ሠ -> ሰ
    series(0x12D0, 0x12A0, 7)   # ዐ -> አ
    series(0x1340, 0x1338, 7)   # ፀ -> ጸ
    # 1st and 4th orders sound the same for these two consonants
    for cp in (0x1203, 0x1213, 0x1283):     # ሃ ሓ ኃ -> ሀ
        table[cp] = 0x1200
    for cp in (0x12A3, 0x12D3):             # ኣ ዓ -> አ
        table[cp] = 0x12A0
    table[0x1217] = 0x128B                  # ሗ -> ኋ
    return table


HOMOPHONES = _build_homophone_table()
INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
ETHIOPIC_LETTER = re.compile(r"[\u1200-\u135a\u1380-\u138f\u2d80-\u2ddf]")
LATIN_LETTER = re.compile(r"[A-Za-z]")


def clean(text):
    text = INVISIBLE.sub("", unicodedata.normalize("NFC", text))
    # control characters and Unicode line separators become spaces
    text = "".join(" " if unicodedata.category(c) in ("Cc", "Zl", "Zp") else c
                   for c in text)
    return " ".join(text.split())


def normalize_amharic(text):
    text = clean(text).replace("፡፡", "።").replace("::", "።")
    return text.translate(HOMOPHONES)


# ------------------------------------------------------------------- alignment

def read_lines(path):
    """Split on newline only; str.splitlines() also splits on U+2028 etc."""
    lines = Path(path).read_bytes().decode("utf-8-sig").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [line.rstrip("\r") for line in lines]


BEADS = {(1, 1): 0.89, (1, 0): 0.005, (0, 1): 0.005, (2, 1): 0.045, (1, 2): 0.045}


def align(am, en, band):
    """Banded Gale-Church alignment, using shared digits as extra anchors."""
    n, m = len(am), len(en)
    la, le = [len(s) for s in am], [len(s) for s in en]
    da = [frozenset(re.findall(r"[0-9]+", s)) for s in am]
    de = [frozenset(re.findall(r"[0-9]+", s)) for s in en]
    ratio = sum(le) / max(sum(la), 1)
    band = max(band, abs(n - m) + 5)
    penalty = {k: -math.log(v) for k, v in BEADS.items()}

    def cost(i, j, di, dj):
        if di == 0 or dj == 0:
            return penalty[di, dj] + 3.0
        ls, lt = sum(la[i - di:i]), sum(le[j - dj:j])
        mean = max((ls + lt / ratio) / 2, 1)
        delta = (lt - ls * ratio) / math.sqrt(mean * 6.8)
        c = penalty[di, dj] - math.log(max(math.erfc(abs(delta) / 1.4142), 1e-300))
        a = frozenset().union(*da[i - di:i])
        b = frozenset().union(*de[j - dj:j])
        if a or b:
            c += 4.0 * (1 - len(a & b) / len(a | b)) - 2.0 * bool(a & b)
        return c

    rows, back, prev = [], [], {}
    for i in range(n + 1):
        mid = round(i * m / max(n, 1))
        cur, bp = {}, {}
        for j in range(max(0, mid - band), min(m, mid + band) + 1):
            if i == 0 and j == 0:
                cur[0] = 0.0
                continue
            best, arg = math.inf, None
            for di, dj in BEADS:
                if di > i or dj > j:
                    continue
                source = cur if di == 0 else prev if di == 1 else rows[-2]
                base = source.get(j - dj)
                if base is None:
                    continue
                total = base + cost(i, j, di, dj)
                if total < best:
                    best, arg = total, (di, dj)
            if arg:
                cur[j], bp[j] = best, arg
        rows = [prev, cur]          # only the last two rows are needed
        prev = cur
        back.append(bp)

    path, i, j = [], n, m
    while i or j:
        di, dj = back[i][j]
        i, j = i - di, j - dj
        path.append((i, j, di, dj))
    return path[::-1]


def realign(am, en, band, margin, report_path):
    """Keep 1-1 beads that are not within `margin` beads of a break."""
    path = align(am, en, band)
    breaks = [k for k, (_, _, di, dj) in enumerate(path) if (di, dj) != (1, 1)]
    drop = {k + o for k in breaks for o in range(-margin, margin + 1)}
    with open(report_path, "w", encoding="utf-8") as f:
        for k in breaks:
            f.write(f"===== break: {path[k][2]} Amharic to {path[k][3]} English lines =====\n")
            for x in range(max(0, k - margin - 2), min(len(path), k + margin + 3)):
                i, j, di, dj = path[x]
                f.write(f"{'>>' if x == k else '  '} am line {i + 1}: {' | '.join(am[i:i + di])}\n")
                f.write(f"{'>>' if x == k else '  '} en line {j + 1}: {' | '.join(en[j:j + dj])}\n\n")
    pairs = [(am[i], en[j]) for k, (i, j, di, dj) in enumerate(path)
             if (di, dj) == (1, 1) and k not in drop]
    return pairs, len(breaks)


# ------------------------------------------------------------ filtering, split

JUNK = re.compile(
    r"https?://|ftp://|www\.|[\w.+-]+@[\w-]+\.\w+"      # URLs, e-mail addresses
    r"|\b[\w-]+\.(?:com|org|net|gov|edu)\b"             # bare domains
    r"|</?[A-Za-z][^<>]*>|&#?\w+;|\ufffd",                # HTML, broken characters
    re.IGNORECASE)


def filter_pairs(pairs, max_len, max_ratio, stats):
    left = stats["pairs_left_after"] = {}

    def step(name, rows):
        left[name] = len(rows)
        print(f"  after {name:<22}{len(rows):>9,} pairs left")
        return rows

    # NFC, invisible/control characters, extra spaces
    pairs = [(clean(a), clean(e)) for a, e in pairs]
    pairs = step("NFC_cleaning", pairs)
    pairs = step("empty_removal", [(a, e) for a, e in pairs if a and e])
    # first duplicate check: exact repeated pairs
    pairs = step("first_duplicate_check", list(dict.fromkeys(pairs)))
    pairs = step("url_and_junk_check", [(a, e) for a, e in pairs
                                        if not JUNK.search(a) and not JUNK.search(e)])
    pairs = step("wrong_script_check", [
        (a, e) for a, e in pairs
        if ETHIOPIC_LETTER.search(a) and LATIN_LETTER.search(e)
        and len(ETHIOPIC_LETTER.findall(e)) <= len(LATIN_LETTER.findall(e))])

    def length_ok(a, e):
        short, long = sorted((len(a.split()), len(e.split())))
        return long <= max_len and (long <= 8 or long / short <= max_ratio)

    pairs = step("length_filtering", [p for p in pairs if length_ok(*p)])
    pairs = [(normalize_amharic(a), e) for a, e in pairs]
    pairs = step("Amharic_normalization", pairs)

    # final duplicate check: a repeat on EITHER side is dropped, ignoring
    # punctuation and English case, so no sentence can leak across splits
    kept, seen_am, seen_en = [], set(), set()
    for am, en in pairs:
        key_am = re.sub(r"[\W_]+", "", am)
        key_en = re.sub(r"[\W_]+", "", en.lower())
        if key_am not in seen_am and key_en not in seen_en:
            seen_am.add(key_am)
            seen_en.add(key_en)
            kept.append((am, en))
    return step("final_duplicate_check", kept)


def split_pairs(pairs, seed):
    pairs = pairs[:]
    random.Random(seed).shuffle(pairs)
    n_val = n_test = len(pairs) // 10
    n_train = len(pairs) - n_val - n_test
    return {"train": pairs[:n_train],
            "val": pairs[n_train:n_train + n_val],
            "test": pairs[n_train + n_val:]}


def write_lines(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


# ---------------------------------------------------------------- tokenization

def tokenize_smt(splits, out):
    """M1: word tokenization. Moses rules for English, punctuation split for Amharic."""
    from sacremoses import MosesTokenizer
    moses = MosesTokenizer(lang="en")
    punct = re.compile(r"([።፣፤፥፦፧፨፡!?;:\"“”‘’()\[\]{}«»…/]|(?<![0-9])[.,]|[.,](?![0-9]))")
    for name, pairs in splits.items():
        write_lines(out / "smt" / f"{name}.am",
                    [" ".join(punct.sub(r" \1 ", a).split()) for a, _ in pairs])
        write_lines(out / "smt" / f"{name}.en",
                    [moses.tokenize(e, return_str=True) for _, e in pairs])


def tokenize_subword(splits, out, vocab_size, seed):
    """M2, M3: SentencePiece models learned from the TRAINING set only."""
    import sentencepiece as spm
    spm.set_random_generator_seed(seed)
    folder = out / "spm"
    folder.mkdir(parents=True, exist_ok=True)
    for side, lang in enumerate(("am", "en")):
        spm.SentencePieceTrainer.train(
            input=str(out / "clean" / f"train.{lang}"),
            model_prefix=str(folder / lang),
            vocab_size=vocab_size, model_type="unigram", character_coverage=1.0,
            hard_vocab_limit=False, pad_id=0, unk_id=1, bos_id=2, eos_id=3)
        sp = spm.SentencePieceProcessor(model_file=str(folder / f"{lang}.model"))
        for name, pairs in splits.items():
            write_lines(folder / f"{name}.{lang}",
                        [" ".join(sp.encode(p[side], out_type=str)) for p in pairs])


# ------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--am", required=True)
    ap.add_argument("--en", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-len", type=int, default=80, help="max words per sentence")
    ap.add_argument("--max-ratio", type=float, default=4.0)
    ap.add_argument("--vocab-size", type=int, default=8000)
    ap.add_argument("--band", type=int, default=30, help="alignment search width")
    ap.add_argument("--margin", type=int, default=3, help="pairs dropped each side of a break")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    am, en = read_lines(args.am), read_lines(args.en)
    stats = {"seed": args.seed, "raw_am_lines": len(am), "raw_en_lines": len(en)}
    print(f"Read {len(am):,} Amharic and {len(en):,} English lines")

    if len(am) != len(en):
        print("Line counts differ: realigning (this can take a few minutes)...")
        pairs, stats["alignment_breaks"] = realign(
            am, en, args.band, args.margin, out / "alignment_report.txt")
        print(f"{stats['alignment_breaks']} break(s). CHECK {out / 'alignment_report.txt'}")
    else:
        pairs = list(zip(am, en))
    stats["pairs_after_alignment"] = len(pairs)

    pairs = filter_pairs(pairs, args.max_len, args.max_ratio, stats)
    stats["pairs_after_cleaning"] = len(pairs)
    splits = split_pairs(pairs, args.seed)
    stats["split_sizes"] = {k: len(v) for k, v in splits.items()}

    for name, rows in splits.items():
        write_lines(out / "clean" / f"{name}.am", [a for a, _ in rows])
        write_lines(out / "clean" / f"{name}.en", [e for _, e in rows])
    tokenize_smt(splits, out)
    tokenize_subword(splits, out, args.vocab_size, args.seed)

    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
