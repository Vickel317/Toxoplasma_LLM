"""Automatic reason checks for all three models (no human labels needed).

Run from ~/Toxoplasma_Timothy with the venv active:
    python scripts/auto_checks.py

Reads (never changes) the greedy results of Mistral (~/Toxoplasma_Vickel), Llama (~/Toxoplasma_Timothy) and
Qwen (~/Toxoplasma_Qwen), and checks every reason the model gave:
  1. cites       - with-papers runs: does the reason give a passage number?
  2. pregnancy   - "pregnant / trimester -> increases": always wrong (pregnancy doesn't raise the chance of
                   infection, it makes a new infection more serious)
  3. contradicts - the reason states something the person's own profile says the opposite of
                   (e.g. "has contact with cats" when the profile says "has no contact with cats")
     confused    - the stated fact is wrong but the direction fits the real answer
                   (e.g. "eating raw vegetables -> decreases" for someone who never eats them): bad wording
     wrong_dir   - the fact matches the profile but points the wrong way
                   (e.g. "keeps cats -> decreases", "never touches soil -> increases")
     Only clear-cut topics are checked: keeping cats, cat contact, cat litter, soil, raw vegetables,
     raw/undercooked meat, un-boiled water. Other reasons are left unchecked (not counted as right or wrong).
  4. both_dirs   - the same reason (same wording) is given as "increases" for some people and
                   "decreases" for others in the same run: a sign of inconsistency.

This complements the hand-labelling (Q1/Q2 in the label sheets); it does not replace it.
Output: results/auto_checks_summary.csv (one row per model x run) and
        results/auto_checks_reasons.csv (every reason with its flags, to spot-check by hand).
"""
import json, os, re
import pandas as pd

ROOT = "/home/binus/lecturers/feri"
MODELS = [("Mistral", "Toxoplasma_Vickel"), ("Llama", "Toxoplasma_Timothy"), ("Qwen", "Toxoplasma_Qwen")]
RUNS = [("Jakarta", "no papers", "no_papers_186", "data/toxo_llm_text.csv"),
        ("Jakarta", "with papers", "with_papers_186", "data/toxo_llm_text.csv"),
        ("Makassar", "no papers", "no_papers_makassar", "data/makassar_llm_text.csv"),
        ("Makassar", "with papers", "with_papers_makassar", "data/makassar_llm_text.csv")]


# ---------- what the profile says (True = exposed, False = not exposed, None = not asked) ----------
def has(text, yes, no):
    """True if the 'yes' phrase is in the profile, False if the 'no' phrase is, None if neither."""
    if re.search(no, text):
        return False
    if re.search(yes, text):
        return True
    return None


def profile_facts(text, site):
    t = text.lower()
    if site == "Makassar":
        return {
            "keeps_cat":   has(t, r"\bkeeps a cat", r"does not keep a cat"),
            "cat_contact": has(t, r"has contact with cats", r"has no contact with cats"),
            "litter":      has(t, r"\bcleans cat litter", r"does not clean cat litter"),
            "soil":        has(t, r"\btouches soil", r"never touches soil"),
            "raw_veg":     has(t, r"\bate raw vegetables", r"did not eat raw vegetables"),
            "raw_meat":    has(t, r"\bate undercooked chicken satay", r"did not eat undercooked chicken satay"),
            "unboiled":    has(t, r"\bdrank un-boiled water", r"did not drink un-boiled water"),
        }
    # Jakarta: no questions on cat contact or litter; "raw meat" = any raw meat, poultry, fish or seafood
    raw = {k: has(t, rf"eats raw {k}", rf"never eats raw {k}") for k in ("beef", "chicken", "fish", "seafood")}
    return {
        **{f"raw_{k}": v for k, v in raw.items()},
        "keeps_cat":   has(t, r"kept a cat in the past year", r"did not keep a cat|has not kept a cat|never kept a cat"),
        "cat_contact": None,
        "litter":      None,
        "soil":        has(t, r"farms, gardens or touches soil", r"never farms, gardens or touches soil"),
        "raw_veg":     has(t, r"eats raw vegetables", r"never eats raw vegetables"),
        "unboiled":    (lambda w: None if not w else w.group(1).startswith("drinks well, river or ground water"))(
                           re.search(r"water and soil: ([^;]*)", t)),
    }


# ---------- what the reason claims ----------
NEG = re.compile(r"\b(no|not|never|non|none|without|avoids?|doesn'?t|didn'?t|does not|did not|lack of|absence)\b")


def reason_claim(factor, site):
    """(topic, claims_exposed) or (None, None) when the reason is not one of the clear-cut topics."""
    f = factor.lower().replace("-", " ")
    neg = bool(NEG.search(f))
    if re.search(r"fa?eces|poop|stool|dropping|\bvet\b|\btest", f):   # cat faeces near home, vet checks: not checked
        return None, None
    if neg and re.search(r"often|rarely|frequent|regular|daily|sometimes|occasional", f):
        return None, None                                                # "does not ... often": not clear-cut
    if "litter" in f:
        return "litter", not neg
    if re.search(r"\bcats?\b|kitten", f):
        if re.search(r"contact|touch|exposure|interact", f) and site == "Makassar":
            return "cat_contact", not neg
        if re.search(r"keep|kept|own|raise|pet|has a cat|have a cat|cat ownership", f):
            return "keeps_cat", not neg
        return None, None
    if re.search(r"\bsoil|garden|farm", f) and not re.search(r"glove|wash", f):
        return "soil", not neg
    if re.search(r"vegetable|veggie|lalapan|salad", f) and not re.search(r"wash|clean", f):
        return "raw_veg", not neg
    if site == "Makassar" and re.search(r"satay|undercooked|raw meat|raw chicken", f):
        return "raw_meat", not neg
    if site == "Jakarta" and re.search(r"\braw\b", f) and not re.search(r"handl|cook|prepar|touch", f):
        kinds = [k for k, pat in JAK_MEAT.items() if re.search(pat, f)]
        if kinds:
            return "raw:" + "+".join(kinds), not neg
    if re.search(r"un ?boiled|untreated", f) and not re.search(r"bath|wash|cook", f):
        return "unboiled", not neg
    if re.search(r"drink", f) and re.search(r"well|river|ground water", f) and not re.search(r"bath|wash|cook", f):
        return "unboiled", not neg
    return None, None


# Jakarta raw-food reasons: which profile items they refer to ("raw meat" = beef-type meat and poultry)
JAK_MEAT = {"beef": r"meat|beef|buffalo|goat|lamb|pork", "chicken": r"meat|chicken|duck|poultry",
            "fish": r"fish|shrimp", "seafood": r"seafood|clam|squid|shellfish"}
# "eats raw beef less than twice a month -> decreases" is a fair relative judgement, so the direction of
# reasons with a frequency word is not judged (the fact itself still is)
FREQ = re.compile(r"less than|rarely|seldom|once|occasional|infrequent")


def fact_for(topic, facts):
    """Profile value for a topic; for combined Jakarta raw-food topics: yes if any named kind is yes."""
    if not topic.startswith("raw:"):
        return facts.get(topic)
    vals = [facts.get(f"raw_{k}") for k in topic[4:].split("+")]
    if any(v is None for v in vals):
        return None
    return any(vals)


PREG = re.compile(r"pregnan|trimester")
PREG_NOT = re.compile(r"history|miscarriage|previous|number|birth|gravid|parity")


def main():
    reasons, summary = [], []
    for model, folder in MODELS:
        for site, cond, name, data in RUNS:
            path = os.path.join(ROOT, folder, "results", f"{name}.jsonl")
            if not os.path.exists(path):
                print(f"missing: {path}")
                continue
            profiles = {f"P{int(r.row_id):03d}": r.text for r in pd.read_csv(os.path.join(ROOT, folder, data)).itertuples()}
            rows = []
            for line in open(path, encoding="utf-8"):
                p = json.loads(line)
                if not p.get("answer"):
                    continue
                facts = profile_facts(profiles[p["pid"]], site)
                for n, f in enumerate(p["answer"].get("risk_factors", []), 1):
                    if not isinstance(f, dict):
                        continue
                    factor = str(f.get("factor", "")).strip()
                    direction = str(f.get("direction", "")).strip().lower()
                    topic, claims = reason_claim(factor, site)
                    truth = fact_for(topic, facts) if topic else None
                    checked = topic is not None and truth is not None and direction in ("increases", "decreases")
                    # The stated fact is wrong. If the direction still fits the person's real answer
                    # (e.g. "eating raw vegetables -> decreases" for someone who never eats them), the model
                    # most likely meant the opposite and worded it badly: counted as "confused", not "contradicts".
                    fact_wrong = checked and claims != truth
                    fits_truth = (truth and direction == "increases") or (not truth and direction == "decreases")
                    confused = fact_wrong and fits_truth
                    contradicts = fact_wrong and not fits_truth
                    wrong_dir = checked and not fact_wrong and not FREQ.search(factor.lower()) and \
                        ((claims and direction == "decreases") or (not claims and direction == "increases"))
                    pregnancy = bool(PREG.search(factor.lower())) and not PREG_NOT.search(factor.lower()) \
                        and direction == "increases"
                    rows.append({"model": model, "site": site, "condition": cond, "pid": p["pid"],
                                 "true_label": p["true_label"], "reason_no": n, "factor": factor,
                                 "direction": direction, "passage": f.get("passage") if "passage" in f else "",
                                 "topic": topic or "", "profile_says": "" if truth is None else ("yes" if truth else "no"),
                                 "reason_says": "" if topic is None else ("yes" if claims else "no"),
                                 "checked": checked, "contradicts": contradicts, "confused": confused, "wrong_dir": wrong_dir,
                                 "pregnancy_mistake": pregnancy})
            df = pd.DataFrame(rows)
            key = df.factor.str.lower().str.replace(r"[^a-z ]", "", regex=True).str.strip()
            dirs = df.assign(key=key).groupby("key").direction.agg(lambda d: {"increases", "decreases"} <= set(d))
            df["both_dirs"] = key.map(dirs)
            reasons.append(df)
            cited = pd.to_numeric(df.passage, errors="coerce").between(1, 5)
            chk = df[df.checked]
            summary.append({
                "model": model, "site": site, "condition": cond, "people": df.pid.nunique(), "reasons": len(df),
                "cites_passage_%": round(100 * cited.mean(), 1) if cond == "with papers" else None,
                "pregnancy_mistake_%": round(100 * df.pregnancy_mistake.mean(), 1),
                "checked_reasons": len(chk),
                "checked_%_of_all": round(100 * len(chk) / len(df), 1),
                "contradicts_profile_%": round(100 * chk.contradicts.mean(), 1) if len(chk) else None,
                "confused_wording_%": round(100 * chk.confused.mean(), 1) if len(chk) else None,
                "wrong_direction_%": round(100 * chk.wrong_dir.mean(), 1) if len(chk) else None,
                "both_directions_%": round(100 * df.both_dirs.mean(), 1),
            })

    out = pd.concat(reasons, ignore_index=True)
    summ = pd.DataFrame(summary)
    os.makedirs("results", exist_ok=True)
    out.to_csv("results/auto_checks_reasons.csv", index=False)
    summ.to_csv("results/auto_checks_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(summ.to_string(index=False))
    print("\ncontradicts / confused / wrong direction = share of CHECKED reasons; the rest = share of all reasons.")
    print("Saved results/auto_checks_summary.csv and results/auto_checks_reasons.csv")


if __name__ == "__main__":
    main()
