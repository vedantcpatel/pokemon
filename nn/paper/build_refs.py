"""Write <doc>/sections/references.tex keeping only the entries cited in that document."""
import re, sys, glob
import os
doc = sys.argv[1]; d = os.path.join(os.path.dirname(os.path.abspath(__file__)), doc)
full = open(f"{d}/sections/references_full.tex", encoding="utf-8").read()
txt = "".join(open(f, encoding="utf-8").read() for f in glob.glob(f"{d}/sections/*.tex") if not f.endswith(("references.tex", "references_full.tex")))
cited = set(k.strip() for m in re.findall(r"\\cite[pt]?\*?(?:\[[^\]]*\])*\{([^}]*)\}", txt) for k in m.split(","))
head, rest = full.split("\\bibitem", 1); rest = "\\bibitem" + rest
end = rest.rfind("\\end{thebibliography}"); body, tail = rest[:end], rest[end:]
items = re.split(r"(?=\\bibitem)", body); keep = [it for it in items if it.strip() and re.match(r"\\bibitem\[[^\]]*\]\{([^}]*)\}", it).group(1) in cited]
missing = cited - set(re.match(r"\\bibitem\[[^\]]*\]\{([^}]*)\}", it).group(1) for it in items if it.strip())
open(f"{d}/sections/references.tex", "w", encoding="utf-8").write(head + "".join(keep).rstrip() + "\n\n" + tail)
print(doc, "cited", len(cited), "kept", len(keep), "of", len([i for i in items if i.strip()]), "missing", missing)
