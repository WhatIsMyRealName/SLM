"""Rapport autonome. Seuls les journaux et métadonnées sont lus, jamais les poids."""

from html import escape
import json
from pathlib import Path
from typing import NamedTuple


class Point(NamedTuple):
    step: int
    tokens: int
    elapsed: float
    value: float


def reduce_points(points: list[Point], limit: int = 500) -> list[Point]:
    """Conserver les bornes et les deux extrema de chaque fenêtre chronologique."""
    if len(points) <= limit:
        return points
    windows = (limit - 2) // 2
    width = (len(points) - 2 + windows - 1) // windows
    result = [points[0]]
    for start in range(1, len(points) - 1, width):
        group = points[start:min(start + width, len(points) - 1)]
        result.extend(sorted({min(group, key=lambda p: p.value), max(group, key=lambda p: p.value)}))
    return result + [points[-1]]


CHARTS = {
    "train_loss": "Perte d’entraînement", "validation_loss": "Perte de validation",
    "gap": "Écart validation − entraînement", "validation_perplexity": "Perplexité de validation",
    "learning_rate": "Taux d’apprentissage", "gradient_norm": "Norme du gradient avant écrêtage",
    "tokens_per_second": "Débit global · tokens/s", "compute_tokens_per_second": "Débit de calcul · tokens/s",
    "step_seconds": "Calcul par pas · s", "elapsed_seconds": "Temps cumulé · s",
    "peak_cpu_memory_bytes": "Pic mémoire du processus · Mio",
    "peak_device_memory_bytes": "Pic mémoire accélérateur · Mio",
    "eta_seconds": "Temps restant estimé · s", "epoch": "Époque",
    "dialogues": "Dialogues traités", "supervised_tokens": "Cibles supervisées",
    "ratio": "Part supervisée · %", "epoch_loss": "Perte moyenne par époque complète",
}


def read_run(path: Path) -> dict:
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    rows = []
    journal = path / "metrics.jsonl"
    if journal.exists():
        with journal.open("rb") as stream:
            for raw in stream:
                if raw.endswith(b"\n"):
                    row = json.loads(raw)
                    if "validation_loss" in row:
                        row["gap"] = row["validation_loss"] - row["train_loss"]
                    row["ratio"] = 100 * row["supervised_tokens"] / row["tokens"]
                    rows.append(row)
    if meta["phase"] == "sft":
        previous, targets, total = 0, 0, 0.0
        for row in rows:
            count = row["supervised_tokens"] - previous
            previous = row["supervised_tokens"]
            targets += count
            total += count * row["train_loss"]
            if row["dialogues"] % meta["sequences"] == 0:
                if rows[0]["step"] == 1 or row["epoch"] > rows[0]["epoch"]:
                    row["epoch_loss"] = total / targets
                targets, total = 0, 0.0
    series = {}
    for key in CHARTS:
        scale = 1024**2 if key.endswith("_bytes") else 1
        points = [Point(r["step"], r["tokens"], r["elapsed_seconds"], r[key] / scale)
                  for r in rows if key in r]
        if points:
            series[key] = reduce_points(points)
    latest = max((p.name for p in path.glob("step-*.pt")), default="—")
    return {"name": str(path), "meta": meta, "latest": latest, "series": series,
            "last": rows[-1] if rows else {},
            "best": min((r["validation_loss"] for r in rows if "validation_loss" in r), default=None)}


def table(runs: list[dict]) -> str:
    fields = {}
    for index, run in enumerate(runs):
        meta, last = run["meta"], run["last"]
        values = {
            "Expérience": run["name"], "Progression": f'{last.get("progress", 0):.1%}',
            "Meilleure validation": run["best"], "Pas": last.get("step"), "Tokens": last.get("tokens"),
            "Cibles": last.get("supervised_tokens"), "Époque": last.get("epoch"),
            "Durée (s)": last.get("elapsed_seconds"), "Tokens/s": last.get("tokens_per_second"),
            "Dernière sauvegarde": run["latest"], "Initialisation": meta["origin"],
            "Matériel": meta["hardware"], "Backend": meta["device"], "Paramètres": meta["parameters"],
            "Début": meta["started"], "Séquences": meta["sequences"],
        }
        for section in ("model", "training"):
            values.update({f"{section}.{k}": v for k, v in meta["config"][section].items()})
        for key, value in values.items():
            if key not in fields:
                fields[key] = [None] * len(runs)
            fields[key][index] = value
    html = ['<div class="scroll"><table>']
    for key, values in fields.items():
        different = key.startswith(("model.", "training.")) and len(set(map(str, values))) > 1
        html.append(f'<tr class="{"diff" if different else ""}"><th>{escape(key)}</th>')
        for value in values:
            label = "—" if value is None else f"{value:.6g}" if isinstance(value, float) else str(value)
            html.append(f"<td>{escape(label)}</td>")
        html.append("</tr>")
    return "".join(html) + "</table></div>"


def report(paths: list[Path], output: Path) -> None:
    if output.suffix.lower() != ".html":
        raise ValueError("Choisir un fichier de sortie .html")
    groups = {}
    for path in paths:
        run = read_run(path)
        groups.setdefault(run["meta"]["phase"], []).append(run)
    parts = [HEADER]
    charts = []
    for phase, runs in groups.items():
        parts.append("<h2>Préentraînement</h2>" if phase == "pretrain" else
                     "<h2>SFT</h2><p>Perte et perplexité sur les productions supervisées de l’assistant.</p>")
        validation = {(tuple(sorted((k, v) for k, v in r["meta"]["files"].items() if k.startswith("validation."))),
                       r["meta"]["tokenizer_sha256"], r["meta"]["config"]["training"]["eval_batches"],
                       r["meta"]["config"]["training"]["sequence_length"]) for r in runs}
        if len(validation) > 1:
            parts.append("<aside>Validations différentes. Les pertes ne sont pas directement comparables.</aside>")
        parts.append('<details><summary>Résultats et configurations · différences surlignées</summary>')
        parts.append(table(runs) + "</details>")
        for i, run in enumerate(runs):
            last = run["last"]
            best = run["best"]
            label = "sans validation" if best is None else f"meilleure perte {best:.4g}"
            parts.append(f'<p><b style="color:hsl({i*137+178},70%,32%)">● {escape(run["name"])}</b>'
                         f' · {last.get("progress", 0):.1%} · {last.get("tokens", 0):,} tokens · {label}</p>')
        parts.append('<div class="grid">')
        for key, title in CHARTS.items():
            series = [r["series"].get(key, []) for r in runs]
            if not any(series):
                continue
            clips = [r["meta"]["config"]["training"]["gradient_clip"] for r in runs] if key == "gradient_norm" else []
            charts.append([series, clips])
            parts.append(f'<section><h3>{title}</h3><svg viewBox="0 0 510 210" aria-label="{title}"></svg>')
            if clips:
                parts.append("<small>Pointillés · seuil d’écrêtage. Points rouges · dépassements.</small>")
            parts.append("</section>")
        parts.append("</div>")
    data = json.dumps(charts, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    parts.append("<script>const charts=" + data + ";\n" + SCRIPT + "</script></body></html>")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text("".join(parts), encoding="utf-8")


HEADER = """<!doctype html><html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>SLM · Entraînements</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1450px;padding:3vw;background:#f3f6fa;color:#17283f;
font:16px/1.5 system-ui}h1{letter-spacing:-.04em;margin:0}h2{margin-top:2em}h3{font-size:16px;margin:0 0 12px}
header{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px}
select,section,details{background:white;border:1px solid #dfe5ec;border-radius:12px;padding:16px}
select,summary{cursor:pointer;font:inherit}select{padding:8px}.grid{display:grid;gap:16px;
grid-template-columns:repeat(auto-fit,minmax(min(450px,100%),1fr))}section{min-width:0}
svg{width:100%;display:block}text{fill:#4a6078;font:12px system-ui}small{color:#52657e}
aside,.diff{background:#ffefc5}aside{padding:12px;margin-bottom:12px}.scroll{overflow:auto;max-height:55vh}
table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:7px;text-align:left;border-bottom:1px solid #dde4ee}
tr:first-child{position:sticky;top:0;background:#e8f2f5}p,td{overflow-wrap:anywhere}
</style></head><body><header><h1>SLM · Entraînements</h1>
<label>Axe horizontal <select id="axis"><option>Pas</option><option>Tokens lus</option>
<option>Temps cumulé (s)</option></select></label></header>
<small>Survolez une mesure pour lire sa valeur. Les séries longues conservent les extrema par fenêtre.</small>
<noscript>Activez JavaScript pour afficher les courbes. Les tableaux restent accessibles.</noscript>"""

SCRIPT = """
const axis = document.getElementById('axis');
const fmt = n => Number(n.toPrecision(4)).toLocaleString('fr-FR',{maximumSignificantDigits:4});
function draw(){
 document.querySelectorAll('svg').forEach((svg,index)=>{
  const [lines,clips]=charts[index], a=axis.selectedIndex;
  let xmax=0,lo=Infinity,hi=-Infinity;
  for(const line of lines) for(const p of line){
   xmax=Math.max(xmax,p[a]);lo=Math.min(lo,p[3]);hi=Math.max(hi,p[3]);
  }
  for(const c of clips){lo=Math.min(lo,c);hi=Math.max(hi,c)}
  if(lo===hi){lo-=0.5;hi+=0.5}
  const x=v=>85+395*v/(xmax||1), y=v=>172-155*(v-lo)/(hi-lo);
  let html='';
  for(let i=0;i<=4;i++){
   const h=172-155*i/4;
   html+='<path stroke="#e1e7ee" d="M85 '+h+'H480"/>';
   html+='<text x="77" y="'+(h+4)+'" text-anchor="end">'+fmt(lo+(hi-lo)*i/4)+'</text>';
   html+='<text x="'+x(xmax*i/4)+'" y="196" text-anchor="middle">'+fmt(xmax*i/4)+'</text>';
  }
  lines.forEach((line,i)=>{
   const color='hsl('+(i*137+178)+',70%,32%)';
   if(clips.length)html+='<path stroke="'+color+'" stroke-dasharray="5 4" d="M85 '+y(clips[i])+'H480"/>';
   const points=line.map(p=>x(p[a])+','+y(p[3])).join(' ');
   html+='<polyline fill="none" stroke="'+color+'" stroke-width="2" points="'+points+'"/>';
   for(const p of line){
    const high=clips.length && p[3]>clips[i];
    html+='<circle cx="'+x(p[a])+'" cy="'+y(p[3])+'" r="'+(high||line.length<40?3:1.6)+'" fill="'+
      (high?'#c23621':color)+'"><title>Exp. '+(i+1)+' · pas '+p[0]+' · '+fmt(p[3])+'</title></circle>';
   }
  });
  svg.innerHTML=html;
 });
}
axis.addEventListener('change',draw);draw();
"""
