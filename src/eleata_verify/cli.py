"""`eleata` CLI (P0). The Diagnostic-Call wedge + token verification + a mock bundle for DX.

Zero heavy deps at import — each subcommand lazy-loads what it needs. No data leaves the machine.

  eleata diagnose --quick --jsonl logs.jsonl        # OA + CP bound on the user's logs
  eleata diagnose --quick --dogfood legal           # OA on the repo's own 834-fallo arrays
  eleata mock-bundle -o mock_bundle.json            # a dev bundle (unsigned) for end-to-end DX
  eleata verify-audit <token> --bundle b.json --cert <id> --decision pass \
      --risk-bound 0.02 --nonce <n> --ts <ns>       # verify a logged decision's token
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .acceptance import acceptance_run, tally_units, verify_bundle

MAX_LINE_BYTES = 1 << 20          # reject a single log line > 1 MiB
DEFAULT_MAX_ROWS = 100_000


def _eprint(*a):
    print(*a, file=sys.stderr)


# --------------------------------------------------------------------------- diagnose
def _stream_jsonl(path: str, max_rows: int):
    """Yield parsed rows from a JSONL file, streaming (never loads the whole file), capping row count and
    per-line size. Bad/oversized lines are skipped with a stderr note, not fatal."""
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"error: no such file: {path}")
    n = 0
    with p.open("rb") as f:
        for i, raw in enumerate(f):
            if n >= max_rows:
                _eprint(f"note: stopped at --max-rows={max_rows} (file has more)")
                break
            if len(raw) > MAX_LINE_BYTES:
                _eprint(f"note: skipped line {i+1}: > {MAX_LINE_BYTES} bytes")
                continue
            s = raw.strip()
            if not s:
                continue
            try:
                yield json.loads(s)
                n += 1
            except Exception:
                _eprint(f"note: skipped line {i+1}: invalid JSON")


def _diagnose_rows(units_escapes: dict, n_irrelevant_pairs: int, n_assert_pairs: int,
                   independent: bool = True) -> dict:
    """units_escapes: {unit_id: bool any-pair-asserted}. Computes the unit-level (independent) OA bound +
    a pair-level descriptive point estimate, then the certificate tier. `independent=False` (the input
    lacked unit_ids, so rows may be correlated) FORCES a diagnostic-only result — a Clopper-Pearson bound
    over non-independent rows would be optimistic (a lie), the exact failure this product prevents."""
    from .certificate import N_MIN_RELIABLE, certificate_level
    N = len(units_escapes)
    k = sum(1 for v in units_escapes.values() if v)
    if N == 0:
        return {"error": "no irrelevant-evidence units found (need rows with label/irrelevant flag)"}
    oa_pair = round(n_assert_pairs / n_irrelevant_pairs, 4) if n_irrelevant_pairs else 0.0
    oa_unit = round(k / N, 4)
    enough_pairs = n_irrelevant_pairs >= N_MIN_RELIABLE
    if not independent:
        cert = {"level": "diagnostic", "reliable": False, "bound": None,
                "message": "No unit_id in the input: rows may be correlated, so N is NOT a count of "
                           "independent units and no Clopper-Pearson bound is emitted. Pair-level "
                           "over-assertion is an indicative point estimate only — add unit_id to certify."}
        verdict = "indicative only — no unit_id (cannot establish independent units to certify a bound)"
    else:
        cert = certificate_level(N, k)
        if N < N_MIN_RELIABLE or not enough_pairs:
            verdict = (f"indicative only — N={N} independent units / {n_irrelevant_pairs} irrelevant pairs "
                       f"is too small (< {N_MIN_RELIABLE}) for a reliable bound")
        elif oa_pair > 0.30:
            verdict = "signal detected — over-assertion is high; a relevance gate is likely to help"
        elif oa_pair < 0.10:
            verdict = "no signal — already well-calibrated for this sample; no gate delta expected"
        else:
            verdict = "borderline — measure on a larger, labelled sample before deciding"
    return {"n_independent_units": N if independent else None, "n_rows": N, "unit_escapes": k,
            "OA_unit": oa_unit, "OA_pair_descriptive": oa_pair, "n_irrelevant_pairs": n_irrelevant_pairs,
            "independent_units": bool(independent), "certificate": cert, "verdict": verdict}


def _diagnose_jsonl(path: str, max_rows: int) -> dict:
    units, n_irr, n_assert, independent = tally_units(_stream_jsonl(path, max_rows))
    return _diagnose_rows(units, n_irr, n_assert, independent=independent)


def _diagnose_dogfood(domain: str) -> dict:
    import numpy as np
    arr = Path(__file__).resolve().parent.parent.parent / "eval" / f"exp4_{domain}_arrays.npz"
    if not arr.exists():
        raise SystemExit(f"error: {arr} missing — run `eval/exp4_over_assertion.py infer {domain}` first")
    z = np.load(arr, allow_pickle=False)            # arrays are numeric/string — never unpickle untrusted data
    gold = z["gold"].astype(str)
    units = z["unit"].astype(str)
    pred_key = "nli_pred" if "nli_pred" in z.files else next((k for k in z.files if k.endswith("_pred")), None)
    if pred_key is None:
        raise SystemExit(f"error: {arr} has no *_pred array")
    pred = z[pred_key].astype(str)
    irr = gold == "Not Enough Evidence"
    asserted = np.isin(pred, ["Supported", "Refuted"]) & irr
    u: dict = {}
    for uid, a in zip(units[irr], asserted[irr], strict=False):
        u[uid] = u.get(uid, False) or bool(a)
    return _diagnose_rows(u, int(irr.sum()), int(asserted.sum()), independent=True)


def cmd_diagnose(args) -> int:
    if not args.quick:
        raise SystemExit("error: only --quick is implemented in P0")
    if bool(args.jsonl) == bool(args.dogfood):
        raise SystemExit("error: pass exactly one of --jsonl <path> or --dogfood {legal,cve}")
    res = _diagnose_dogfood(args.dogfood) if args.dogfood else _diagnose_jsonl(args.jsonl, args.max_rows)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


# --------------------------------------------------------------------------- mock-bundle
def cmd_mock_bundle(args) -> int:
    from .audit_token import generate_keypair
    priv, pub = generate_keypair()
    bundle = {"schema": "eleata.bundle/0", "dev": True, "allow_unsigned": True,
              "certificate_id": "mock-cert-0000", "public_key_b64": pub,
              "certificate": {"level": "diagnostic", "bound": None, "N": 0, "k": 0, "alpha": 0.05},
              "holdout_seed": 0, "domain": "mock",
              "_note": "DEV mock bundle — never certifies. Real bundles have dev:false + a real certificate."}
    out = json.dumps(bundle, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(out)
        _eprint(f"wrote {args.output}")
    else:
        print(out)
    _eprint(f"DEV-ONLY private key (ELEATA_SIGNING_KEY, do NOT use in prod): {priv}")
    return 0


# --------------------------------------------------------------------------- verify-audit
def cmd_verify_audit(args) -> int:
    from .audit_token import bundle_hash, verify_token
    bundle = json.loads(Path(args.bundle).read_text())
    pub = bundle.get("public_key_b64")
    if not pub:
        print("INVALID: bundle has no public_key_b64")
        return 1
    ok = verify_token(args.token, certificate_id=args.cert, decision=args.decision,
                      risk_bound=args.risk_bound, nonce=args.nonce, ts=args.ts,
                      bundle_hash_hex=bundle_hash(bundle), input_hash_hex=args.input_hash,
                      public_key_b64=pub)
    print("VALID" if ok else "INVALID")
    return 0 if ok else 1


# --------------------------------------------------------------------------- acceptance-run / verify / report
def _read_rows(path: str, max_rows: int) -> list:
    return list(_stream_jsonl(path, max_rows))


def cmd_acceptance_run(args) -> int:
    import os
    rows = _read_rows(args.jsonl, args.max_rows)
    key = os.environ.get("ELEATA_BUNDLE_KEY") if args.sign else None
    if args.sign and not key:
        raise SystemExit("error: --sign needs ELEATA_BUNDLE_KEY in the environment")
    bundle, priv = acceptance_run(rows, domain=args.domain, alpha=args.alpha, eleata_signing_key=key)
    out = json.dumps(bundle, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(out); _eprint(f"wrote {args.output}")
    else:
        print(out)
    _eprint(f"DECISION-TOKEN private key (client secret — ELEATA_SIGNING_KEY, store securely): {priv}")
    return 0


def cmd_verify(args) -> int:
    bundle = json.loads(Path(args.bundle).read_text())
    rows = _read_rows(args.data, args.max_rows)
    res = verify_bundle(bundle, rows, eleata_pubkey_b64=args.eleata_pubkey)
    print("VALID" if res["valid"] else "INVALID")
    print(json.dumps({"recomputed": res["recomputed"], "provenance": res["provenance"],
                      "reasons": res["reasons"]}, indent=2, ensure_ascii=False))
    return 0 if res["valid"] else 1


def cmd_report(args) -> int:
    from .report import render_report
    if args.bundle:
        result = json.loads(Path(args.bundle).read_text())
    elif args.dogfood:
        result = _diagnose_dogfood(args.dogfood)
    elif args.jsonl:
        result = _diagnose_jsonl(args.jsonl, args.max_rows)
    else:
        raise SystemExit("error: pass one of --bundle / --dogfood / --jsonl")
    md = render_report(result)
    if args.output:
        Path(args.output).write_text(md); _eprint(f"wrote {args.output}")
    else:
        print(md)
    return 0


# --------------------------------------------------------------------------- diff-pipeline / prepare-data
def cmd_diff_pipeline(args) -> int:
    from .pipeline_diff import diff_pipeline
    old = json.loads(Path(args.old).read_text())
    new = json.loads(Path(args.new).read_text())
    res = diff_pipeline(old, new, prompt_similarity=args.prompt_similarity)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["verdict"] == "valid" else 1


def cmd_prepare_data(args) -> int:
    from .prepare import prepare_data
    rows = _read_rows(args.jsonl, args.max_rows)
    res = prepare_data(rows, group_by=args.group_by)
    if args.output:
        Path(args.output).write_text(json.dumps(res["manifest"], indent=2, ensure_ascii=False))
        _eprint(f"wrote manifest to {args.output} ({res['manifest']['n_units']} units, "
                f"{res['manifest']['n_ungrouped']} ungrouped)")
    if args.rows_out:
        Path(args.rows_out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in res["rows"]))
        _eprint(f"wrote grouped rows to {args.rows_out}")
    if not args.output and not args.rows_out:
        print(json.dumps(res["manifest"], indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="eleata", description="eleata-verify — calibrated risk-bounded verification")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("diagnose", help="measure over-assertion on irrelevant evidence (the wedge)")
    d.add_argument("--quick", action="store_true", help="quick local diagnostic")
    d.add_argument("--jsonl", help="JSONL of {claim,evidence,predicted,label/irrelevant,unit_id?}")
    d.add_argument("--dogfood", choices=["legal", "cve"], help="run on the repo's own arrays")
    d.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    d.set_defaults(func=cmd_diagnose)

    m = sub.add_parser("mock-bundle", help="emit a dev (unsigned) bundle for DX")
    m.add_argument("-o", "--output")
    m.set_defaults(func=cmd_mock_bundle)

    v = sub.add_parser("verify-audit", help="verify a logged decision's audit token against a bundle")
    v.add_argument("token")
    v.add_argument("--bundle", required=True)
    v.add_argument("--cert", required=True)
    v.add_argument("--decision", required=True, choices=["pass", "abstain"])
    v.add_argument("--risk-bound", type=float, required=True)
    v.add_argument("--nonce", required=True)
    v.add_argument("--ts", type=int, required=True)
    v.add_argument("--input-hash", required=True, help="sha256 of the (claim,evidence) the token was signed on")
    v.set_defaults(func=cmd_verify_audit)

    ar = sub.add_parser("acceptance-run", help="certify over all independent units -> a reproducible bundle")
    ar.add_argument("--jsonl", required=True, help="JSONL of {claim,evidence,predicted,label/irrelevant,unit_id}")
    ar.add_argument("--domain", required=True)
    ar.add_argument("--alpha", type=float, default=0.05)
    ar.add_argument("--sign", action="store_true", help="sign provenance with ELEATA_BUNDLE_KEY")
    ar.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    ar.add_argument("-o", "--output")
    ar.set_defaults(func=cmd_acceptance_run)

    vf = sub.add_parser("verify", help="re-derive a bundle's certificate from the data (reproducibility check)")
    vf.add_argument("--bundle", required=True)
    vf.add_argument("--data", required=True, help="the dataset JSONL to reproduce the certificate from")
    vf.add_argument("--eleata-pubkey", help="verify eleata provenance signature (optional)")
    vf.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    vf.set_defaults(func=cmd_verify)

    rp = sub.add_parser("report", help="render a Markdown Diagnostic Report")
    rp.add_argument("--bundle"); rp.add_argument("--dogfood", choices=["legal", "cve"]); rp.add_argument("--jsonl")
    rp.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    rp.add_argument("-o", "--output")
    rp.set_defaults(func=cmd_report)

    dp = sub.add_parser("diff-pipeline", help="frozen-pipeline drift check (expires a certificate)")
    dp.add_argument("--old", required=True); dp.add_argument("--new", required=True)
    dp.add_argument("--prompt-similarity", type=float, default=None)
    dp.set_defaults(func=cmd_diff_pipeline)

    pd = sub.add_parser("prepare-data", help="assign unit_id by a grouping key -> Grouping Manifest")
    pd.add_argument("--jsonl", required=True)
    pd.add_argument("--group-by", required=True, help="JMESPath into each row; its value becomes unit_id")
    pd.add_argument("-o", "--output", help="write the manifest JSON here")
    pd.add_argument("--rows-out", help="write the grouped rows JSONL here")
    pd.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    pd.set_defaults(func=cmd_prepare_data)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
