"""python -m simbench_di {fetch,build,sample,run,score,pipeline}"""

import argparse
import json
from pathlib import Path

SUITE = Path("data/processed/suite")
ENGINE_ALIASES = {
    "verbalized-chat": "simbench_di.engines:VerbalizedChat",
    "token-prob-local": "simbench_di.engines:TokenProbLocal",
    "claude-verbalized": "simbench_di.claude:ClaudeVerbalized",
    "openrouter-decisions": "simbench_di.router:OpenRouterSystemOne",
}


def parse_value(v):
    try:
        return json.loads(v)
    except ValueError:
        return v


def engine_options(args):
    opts = {}
    if getattr(args, "model", None):
        opts["model"] = args.model
    for kv in args.option or []:
        k, _, v = kv.partition("=")
        opts[k] = parse_value(v)
    return opts


def cmd_run(args):
    from decision_index.runner import run

    rows = Path(args.rows or SUITE / "rows.jsonl.gz")
    manifest = json.loads((SUITE / "manifest.json").read_text())
    out = Path(args.out or "runs/" + args.engine)
    final = run(
        ENGINE_ALIASES.get(args.engine, args.engine),
        engine_options(args),
        rows,
        out,
        limit=args.limit,
        compact=args.compact,
        resume=not args.fresh,
        corpus_sha256=manifest["rows_sha256"],
    )
    print(json.dumps(final))
    return out


def cmd_score(args, results=None):
    from simbench_di.score import score

    results = Path(results or args.results)
    rows = Path(args.rows or SUITE / "rows.jsonl.gz")
    s = score(rows, results, SUITE / "manifest.json", args.out or results.parent)
    brief = {
        k: s[k]
        for k in (
            "index",
            "index_by_split",
            "simbench_score",
            "simbench_score_by_split",
            "requests",
            "answered",
            "coverage",
            "complete",
        )
    }
    print(json.dumps(brief, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="simbench_di", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download the pinned SimBench CSVs")
    sub.add_parser("build", help="convert SimBench to Decision Index rows")
    s = sub.add_parser("sample", help="stratified sample of the suite")
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--out", required=True)
    b = sub.add_parser("batch-claude", help="Claude verbalized run through the Message Batches API")
    b.add_argument("--model", required=True)
    b.add_argument("--rows", help="rows file (default: the full suite)")
    b.add_argument("--out", required=True)
    b.add_argument("--effort", default="low")
    b.add_argument("--max-tokens", type=int, default=4096)
    for name in ("run", "score", "pipeline"):
        q = sub.add_parser(name)
        q.add_argument("--rows", help="rows file (default: the full suite)")
        q.add_argument("--out")
        if name != "score":
            q.add_argument("--engine", required=True, help="kit engine name or module:Class")
            q.add_argument("--model")
            q.add_argument(
                "--option", action="append", help="engine option key=value (JSON values ok)"
            )
            q.add_argument("--limit", type=int)
            q.add_argument("--compact", action="store_true")
            q.add_argument("--fresh", action="store_true")
        else:
            q.add_argument("--results", required=True)
    args = p.parse_args(argv)
    if args.cmd == "fetch":
        from simbench_di.fetch import fetch

        print(json.dumps(fetch(), indent=2))
    elif args.cmd == "build":
        from simbench_di.build import build

        m = build()
        print(json.dumps({k: m[k] for k in ("requests", "excluded", "rows_sha256")}, indent=2))
    elif args.cmd == "sample":
        from simbench_di.sample import sample

        print(json.dumps(sample(SUITE / "rows.jsonl.gz", args.n, args.out)))
    elif args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "score":
        cmd_score(args)
    elif args.cmd == "batch-claude":
        from simbench_di.claude_batch import run_batch

        rows = Path(args.rows or SUITE / "rows.jsonl.gz")
        run_batch(rows, args.out, args.model, effort=args.effort, max_tokens=args.max_tokens)
    else:
        out = cmd_run(args)
        cmd_score(args, out / "results.jsonl")


if __name__ == "__main__":
    main()
