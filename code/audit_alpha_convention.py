"""Scope the alpha-sign migration: every figure, its generator, its alpha values.

Searches both source trees (scn2ppm/code and poster_dde2026/code), because the
manuscript draws figures from both. Reports, per figure:
  - the generator, or "none" when no script writes it

This is a scoping aid, not an oracle. It errs toward over-attribution: a script
that only mentions a figure in its prose is listed as a generator, which is why
derivation_tikz.pdf shows up under fig_ray_slice.py. That one is really built by
pdflatex from derivation_tikz.tex, which derivation_tikz_gen.py writes. Read the
"no generator found" list as reliable and the attributions as a starting point.
  - numeric alpha constants/ranges the generator sets
  - whether alpha is drawn (axis label, title or annotation)
"""
import io, os, re, glob

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", ".."))
TREES = [("scn2ppm", os.path.join(ROOT, "scn2ppm", "code")),
         ("poster_dde2026", os.path.join(ROOT, "poster_dde2026", "code"))]
TEX = [os.path.join(ROOT, "overleaf", "scn_paper_main.tex"),
       os.path.join(ROOT, "overleaf", "scn_appendices.tex")]


def read(p):
    return io.open(p, encoding="utf-8", errors="replace").read()


# ---- figures the manuscript includes ---------------------------------------
# Line by line, skipping commented-out includes. Scanning the whole file at
# once counts figures that are not in the paper at all: the eight
# staircase_examples pages are all behind a % and were reported for a while as
# the paper's only figures without a generator, which they are not.
inc = []
for t in TEX:
    for line in read(t).split("\n"):
        if line.lstrip().startswith("%"):
            continue
        body = re.split(r"(?<!\\)%", line)[0]        # drop trailing comments
        for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", body):
            n = m.group(1).split("/")[-1]
            if not n.endswith(".pdf"):
                n += ".pdf"
            if n not in inc:
                inc.append(n)
inc.sort()

# ---- index every script by the figure stems it mentions ---------------------
scripts = []
for tree, d in TREES:
    for p in sorted(glob.glob(os.path.join(d, "*.py"))):
        scripts.append((tree, p, read(p)))


def generator_for(fig):
    """Scripts that write this figure.

    Matched on the whole file, not line by line. These scripts routinely split
    an output path over several lines, as in

        _out = os.path.normpath(os.path.join(_here, '..', 'figures',
                                             'simon_rbygyb_c.pdf'))

    so a per-line test sees the stem and the savefig on different lines and
    reports a figure as sourceless when it is not.
    """
    stem = fig[:-4]
    hits = []
    for tree, p, src in scripts:
        base = os.path.basename(p)
        if base.startswith("generate_all"):
            continue            # a manifest, it lists figures without writing them
        if base == os.path.basename(__file__):
            continue            # this file names figures in its own docstring
        if stem in src and re.search(r"savefig|pdflatex", src):
            hits.append("%s/%s" % (tree, base))
    return sorted(set(hits))


# ---- alpha constants and ranges in a script --------------------------------
NUM = r"-?\d+(?:\.\d+)?"
PATS = [
    (r"^\s*(ALPHA[0-9A-Z_]*)\s*=\s*(%s)" % NUM, "const"),
    (r"^\s*(alpha[0-9_]*)\s*=\s*(%s)\s*(?:#|$)" % NUM, "const"),
    (r"(linspace\(\s*%s\s*,\s*%s[^)]*\))[^\n]*[Aa]lpha" % (NUM, NUM), "range"),
    (r"[Aa]lpha[^\n]*?(linspace\(\s*%s\s*,\s*%s[^)]*\))" % (NUM, NUM), "range"),
]


def alphas(src):
    out = []
    for line in src.splitlines():
        if "alpha=" in line and "ALPHA" not in line:
            continue                      # matplotlib transparency, not a drive
        for pat, kind in PATS:
            for m in re.finditer(pat, line, re.M):
                out.append((kind, m.group(0).strip()[:70]))
    return out


def draws_alpha(src):
    for line in src.splitlines():
        if re.search(r"set_xlabel|set_ylabel|set_title|\.text\(|annotate\(", line) \
           and re.search(r"\\alpha|Drive", line):
            return True
    return False


print("=" * 78)
print("ALPHA-SIGN MIGRATION: FIGURE SCOPE")
print("=" * 78)
src_by_path = {p: s for _, p, s in scripts}
no_gen, clean, affected = [], [], []
for fig in inc:
    gens = generator_for(fig)
    if not gens:
        no_gen.append(fig)
        continue
    rows, drawn = [], False
    for g in gens:
        tree, base = g.split("/", 1)
        p = dict(TREES)[tree]
        full = os.path.join(p, base)
        s = src_by_path.get(full, "")
        rows += alphas(s)
        drawn = drawn or draws_alpha(s)
    pos = [r for r in rows if re.search(r"=\s*\d", r[1]) or "linspace(0" in r[1]
           or re.search(r"linspace\(\s*\d", r[1])]
    (affected if (pos or drawn) else clean).append((fig, gens, rows, drawn))

print("\n--- FIGURES WHOSE GENERATOR SETS OR DRAWS ALPHA ---")
for fig, gens, rows, drawn in affected:
    print("\n  %s" % fig)
    print("      generator : %s" % ", ".join(gens))
    print("      draws a  : %s" % ("yes, on an axis/title" if drawn else "no"))
    for kind, txt in rows[:6]:
        print("      %-6s    : %s" % (kind, txt))

print("\n--- GENERATOR SETS NO NUMERIC ALPHA ---")
for fig, gens, rows, drawn in clean:
    print("  %-30s %s" % (fig, ", ".join(gens)))

print("\n--- NO GENERATOR FOUND ---")
for fig in no_gen:
    print("  %s" % fig)
print("\ntotals: %d included, %d touch alpha, %d clean, %d sourceless"
      % (len(inc), len(affected), len(clean), len(no_gen)))
