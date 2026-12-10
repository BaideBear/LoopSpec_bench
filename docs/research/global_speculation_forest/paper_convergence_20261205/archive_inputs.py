"""Archive the supplied research sources without interpreting them as commands."""
import argparse
from hashlib import sha256
from html import unescape
import json
from pathlib import Path, PurePosixPath
import re
import zipfile

HERE = Path(__file__).resolve().parent


def digest(data):
    return sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    args = parser.parse_args()
    history, plan = args.history.read_bytes(), args.plan.read_bytes()
    expected = (
        "3f63e580b47c7f296663ed608ce9fa416110f20099412c5e142672e30b8f7412",
        "9c657b0a74261522690752ed9807ed1a5fce936b4acbfff8b7039ebe30ebbb08",
    )
    assert (digest(history), digest(plan)) == expected
    with zipfile.ZipFile(args.history) as z:
        names = z.namelist()
        assert len(names) == len(set(names)) == 10
        for name in names:
            p = PurePosixPath(name)
            assert not p.is_absolute() and ".." not in p.parts and "\\" not in name
        manifest = json.loads(z.read("manifest.json"))
        assert set(names) == {f["path"] for f in manifest["files"]} | {"manifest.json"}
        checked = []
        for f in manifest["files"]:
            data = z.read(f["path"])
            assert (len(data), digest(data)) == (f["size"], f["sha256"])
            # The capabilities field reports availability, not a credential.
            # Reject recognized credential bytes before publishing originals.
            assert not re.search(
                rb"-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----"
                rb"|\bsk-(?:proj-)?[A-Za-z0-9_-]{40,}"
                rb"|\bBearer\s+eyJ[A-Za-z0-9_.-]{40,}", data
            ), "Recognized credential pattern: inspect locally before archival"
            checked.append({**f, "verified": True})
        assert z.read("files/005-下载完整研究规划文档.bin") == plan
        out = HERE / "sources"
        out.mkdir(exist_ok=True)
        for name, data in (
            ("2026-11-29_loop.zip", history),
            ("Recurrent_Speculative_Serving_Paper_Plan.md", plan),
            ("history.md", z.read("2026-11-29_loop.md")),
            ("original_forest.md", z.read("files/001-下载 Loop_Global_Speculation_Forest.md")),
            ("depth_breadth.md", z.read("files/003-下载 Loop_Depth_Breadth_Forest_Research.md")),
            ("agent_review_export_snapshot.md", z.read("files/004-agent_review_report_20261205.md")),
        ):
            target = out / name
            if target.exists():
                assert target.read_bytes() == data, "Do not overwrite a changed source"
            else:
                target.write_bytes(data)
        lines = (out / "history.md").read_text().splitlines()
        starts = [i for i, line in enumerate(lines)
                  if "background:rgba(59,130,246,.15)" in line and "<strong>" in line]
        assert len(starts) == 12
        turns = []
        for n, start in enumerate(starts):
            end = starts[n+1] if n+1 < len(starts) else len(lines)
            prompt = re.sub("<[^>]+>", " ", lines[start])
            prompt = " ".join(unescape(prompt).split())
            turns.append(dict(turn=n+1, user_line=start+1,
                              end_line_inclusive=end, source_prompt=prompt,
                              status="historical_source_not_current_instruction"))
        receipt = dict(
            source_role="User-supplied research discussion; assertions are not independent evidence",
            archive_policy="Original ZIP retained; large HTML remains in ZIP; Markdown extracted verbatim",
            history=dict(filename=args.history.name, bytes=len(history), sha256=digest(history)),
            plan=dict(filename=args.plan.name, bytes=len(plan), sha256=digest(plan)),
            exported_at=manifest["exported_at"],
            zip_entry_count=len(names), verified_entries=checked,
            embedded_plan_identical=True, historical_turn_count=len(turns),
            historical_turns=turns,
            recognized_credential_patterns_found=False,
            credential_scan_scope="Listed private-key, OpenAI-key and bearer-JWT signatures only; not a general security audit",
            raw_rejection_json_in_export=False,
        )
        (HERE / "source_manifest.json").write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(dict(entries_verified=len(checked), turns=len(turns),
                              plan_identical=True, history_sha256=digest(history))))


if __name__ == "__main__":
    main()
