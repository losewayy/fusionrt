"""Check paired English and Chinese guides and local Markdown links."""
import argparse
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit


def headings(text):
    anchors = set()
    for title in re.findall(r"^#{1,6} +(.+)$", text, re.M):
        slug = re.sub(r"[^\w -]", "", title.strip().lower()).replace(" ", "-")
        anchor = slug
        n = 0
        while anchor in anchors:
            n += 1
            anchor = f"{slug}-{n}"
        anchors.add(anchor)
    return anchors


def examples(text):
    blocks = re.findall(r"^```([^\n]*)\n(.*?)^```", text, re.M | re.S)
    return [[line.partition("  #")[0].rstrip() for line in block.splitlines()
             if line.strip() and not line.lstrip().startswith("#")] for lang, block in blocks if lang.strip() != "mermaid"]


def numeric_cells(text):
    # Match measurement cells (including prefill / decode pairs), not digits in prose.
    return [(row, col, cell.strip())
            for row, line in enumerate(line for line in text.splitlines() if line.startswith("|"))
            for col, cell in enumerate(line.split("|"))
            if re.fullmatch(r"[\d,./ ×%+-]+", cell) and re.search(r"\d", cell)]


def check(root):
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
    paths = set(tracked.decode().split("\0"))
    guides = {name for name in paths if re.fullmatch(
        r"(?:(?:webui/)?README(?:\.zh-CN)?|docs/[^/]+)\.md", name)}
    pairs = {name.removesuffix(".zh-CN.md") if name.endswith(".zh-CN.md")
             else name[:-3] for name in guides}
    errors = []
    pages = {name: (root / name).read_text(encoding="utf-8") for name in guides}
    prose = {name: re.sub(r"^```.*?^```", "", text, flags=re.M | re.S)
             for name, text in pages.items()}
    for stem in sorted(pairs):
        en, zh = stem + ".md", stem + ".zh-CN.md"
        if en not in pages or zh not in pages:
            errors.append(f"{stem}: missing translation")
            continue
        for name, other in ((en, zh), (zh, en)):
            if f"]({Path(other).name})" not in prose[name]:
                errors.append(f"{name}: missing language switch")
            for link in re.findall(r"\]\(([^)\s]+)\)", prose[name]):
                url = urlsplit(link)
                if url.scheme or url.netloc:
                    continue
                target = (root / name).parent / unquote(url.path) if url.path else root / name
                target = target.resolve().relative_to(root).as_posix()
                if target not in paths and not any(p.startswith(target + "/") for p in paths):
                    errors.append(f"{name}: missing {link}")
                elif target in pages:
                    if target != other and target.endswith(".zh-CN.md") != name.endswith(".zh-CN.md"):
                        errors.append(f"{name}: wrong language for {link}")
                    if url.fragment and unquote(url.fragment) not in headings(prose[target]):
                        errors.append(f"{name}: missing heading for {link}")
        if examples(pages[en]) != examples(pages[zh]):
            errors.append(f"{stem}: examples differ")
        flags = [set(re.findall(r"--[a-zA-Z][\w-]*", pages[n])) for n in (en, zh)]
        if flags[0] != flags[1]:
            errors.append(f"{stem}: different options: {sorted(flags[0] ^ flags[1])}")
        numbers = [numeric_cells(prose[n]) for n in (en, zh)]
        if numbers[0] != numbers[1]:
            errors.append(f"{stem}: table numbers differ")
    if not pages:
        errors.append("No guides found")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"{root.name}: checked {len(pairs)} language pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parents[1])
    check(parser.parse_args().root.resolve())
