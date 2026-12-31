"""Templates of hand-drawn test diagrams (online shop): an HTML sheet to redraw from, and the
ground-truth JSON for each diagram (F01-F09 flowcharts, E01-E07 ER diagrams, 7 with deliberate errors).

Usage:  python groundtruth/real/make_sheet.py   -> groundtruth/real/<ID>.json and drawing_sheet.html
Photos go to data/real_photos/<ID>.jpg. Bounding boxes in the JSON are null until annotated.
"""
import html
import json
import math
import os

OUT = os.path.dirname(os.path.abspath(__file__))

# shape sizes (half width, half height)
SIZE = {"ellipse": (62, 24), "rectangle": (80, 25), "diamond": (92, 42), "attr": (48, 19)}


def flow(nodes_chain, side=None, extra_nodes=(), extra_edges=(), drop_edges=(), dangling=None):
    """Vertical flowchart. nodes_chain: list of (label, shape). side: (from_index, label, shape, edge_label, branch_label_main)."""
    nodes, edges = [], []
    y, cx = 40, 150
    for i, (label, shape) in enumerate(nodes_chain):
        hw, hh = SIZE[shape]
        y += hh
        nodes.append({"label": label, "shape": shape, "x": cx, "y": y})
        y += hh + 46
    for i in range(len(nodes) - 1):
        if i in drop_edges:
            continue
        lab = ""
        if side and i == side[0]:
            lab = side[4]
        edges.append({"a": nodes[i]["label"], "b": nodes[i + 1]["label"], "arrow": True, "label": lab})
    if side:
        i, label, shape, elab, _ = side
        d = nodes[i]
        nodes.append({"label": label, "shape": shape, "x": 375, "y": d["y"]})
        if elab is not None:
            edges.append({"a": d["label"], "b": label, "arrow": True, "label": elab})
    for n in extra_nodes:
        nodes.append(n)
    edges += list(extra_edges)
    h = max(n["y"] for n in nodes) + 50
    return {"nodes": nodes, "edges": edges, "w": 470, "h": h, "dangling": dangling}


def er(e1, rel, e2, attrs, rel_edges=(True, True), direct=False, loose=()):
    """Chen ER: e1 - rel - e2 horizontally; attrs: list of (label, owner_index 0/1, 'top'|'bottom', dx)."""
    nodes = [{"label": e1, "shape": "rectangle", "x": 95, "y": 160},
             {"label": e2, "shape": "rectangle", "x": 465, "y": 160}]
    edges = []
    if direct:
        edges.append({"a": e1, "b": e2, "arrow": False, "label": ""})
    else:
        nodes.append({"label": rel, "shape": "diamond", "x": 280, "y": 160})
        if rel_edges[0]:
            edges.append({"a": e1, "b": rel, "arrow": False, "label": ""})
        if rel_edges[1]:
            edges.append({"a": rel, "b": e2, "arrow": False, "label": ""})
    for label, owner, pos, dx in attrs:
        o = nodes[owner]
        y = 50 if pos == "top" else 270
        nodes.append({"label": label, "shape": "attr", "x": o["x"] + dx, "y": y})
        if label not in loose:
            edges.append({"a": label, "b": o["label"], "arrow": False, "label": ""})
    return {"nodes": nodes, "edges": edges, "w": 560, "h": 320, "dangling": None}


D = []


def add(id_, title, kind, split, photo, layout, defect=None, expected=None, draw_hint=""):
    D.append(dict(id=id_, title=title, kind=kind, split=split, photo=photo, layout=layout,
                  defect=defect, expected=expected, hint=draw_hint))


S, E = ("Start", "ellipse"), ("End", "ellipse")
R = lambda t: (t, "rectangle")
Q = lambda t: (t, "diamond")

# ---------------- flowcharts ----------------
add("F01", "Оформление заказа", "flowchart", "tuning", "Аккуратно, сверху, при дневном свете",
    flow([S, R("Add to Cart"), R("Checkout"), Q("Payment OK?"), R("Ship Order"), E],
         side=(3, "Cancel", "ellipse", "No", "Yes")))
add("F02", "Покупка без развилки", "flowchart", "test", "Аккуратно, сверху",
    flow([S, R("Browse Products"), R("Add to Cart"), R("Pay"), E]))
add("F03", "Сокращения", "flowchart", "test", "Аккуратно, сверху",
    flow([S, R("Create Ord."), Q("Prod. in stock?"), R("Deliver"), E],
         side=(2, "Out of stock", "ellipse", "No", "Yes")),
    draw_hint="Пиши сокращения именно так, с точкой: Ord., Prod.")
add("F04", "Синонимы, небрежно", "flowchart", "test", "Рисуй быстро и небрежно, как на лекции",
    flow([S, R("Buyer places order"), R("Check payment"), R("Send delivery"), E]))
add("F05", "Ошибка: у развилки одна ветка", "flowchart", "tuning", "Аккуратно, сверху",
    flow([S, R("Login"), Q("Customer registered?"), R("Show Cart"), E], side=None),
    defect="У ромба только один выход (Yes), ветки No нет", expected=["decision_branches"],
    draw_hint="Не рисуй вторую стрелку из ромба")
add("F06", "Ошибка: нет End", "flowchart", "test", "Аккуратно, сверху",
    flow([S, R("Add to Cart"), R("Checkout"), R("Pay")]),
    defect="Процесс обрывается на Pay, нет End", expected=["dead_end"])
add("F07", "Ошибка: стрелка в пустоту", "flowchart", "test", "Аккуратно, сверху",
    flow([S, R("Order"), R("Payment"), E], dangling=("Payment", 1)),
    defect="Из Payment вправо идёт стрелка, которая ни к чему не ведёт", expected=["dangling_edge"])
add("F08", "Ошибка: блок ни с чем не соединён", "flowchart", "test", "Под углом (примерно 15°)",
    flow([S, R("Cart"), R("Payment"), E],
         extra_nodes=[{"label": "Delivery", "shape": "rectangle", "x": 375, "y": 195}]),
    defect="Блок Delivery стоит отдельно, без стрелок", expected=["isolated_node"])
add("F09", "Регистрация клиента", "flowchart", "tuning", "Под углом (примерно 15°)",
    flow([S, R("Login"), Q("Client registered?"), R("Checkout"), E],
         side=(2, "Sign up", "ellipse", "No", "Yes")))

D[4]["layout"]["edges"][2]["label"] = "Yes"     # F05: the only branch is labelled Yes

# ---------------- ER diagrams ----------------
add("E01", "Клиент оформляет заказ", "er_diagram", "tuning", "Аккуратно, сверху",
    er("Customer", "places", "Order", [("name", 0, "top", -50), ("email", 0, "bottom", 0), ("date", 1, "top", 30)]))
add("E02", "Заказ содержит товар", "er_diagram", "test", "Аккуратно, сверху",
    er("Order", "contains", "Product", [("id", 0, "top", 0), ("price", 1, "top", -30), ("name", 1, "bottom", 0)]))
add("E03", "Синонимы", "er_diagram", "test", "Небрежно, как на лекции",
    er("Client", "pays", "Payment", [("amount", 1, "top", -30), ("method", 1, "bottom", 0)]))
add("E04", "Корзина покупателя", "er_diagram", "tuning", "С тенью от руки или телефона",
    er("Buyer", "owns", "Cart", [("id", 0, "top", 0), ("total", 1, "bottom", 0)]))
add("E05", "Ошибка: атрибут висит", "er_diagram", "test", "Аккуратно, сверху",
    er("Customer", "places", "Order", [("name", 0, "top", 0), ("email", 0, "bottom", 0), ("date", 1, "top", 30)],
       loose=("email",)),
    defect="Атрибут email не соединён ни с чем", expected=["isolated_node"],
    draw_hint="Нарисуй эллипс email, но без линии")
add("E06", "Ошибка: связь только с одной сущностью", "er_diagram", "tuning", "Аккуратно, сверху",
    er("Order", "delivers", "Delivery", [("date", 0, "top", 0), ("address", 1, "bottom", 0)], rel_edges=(False, True)),
    defect="Ромб delivers соединён только с Delivery, линии к Order нет", expected=["relationship_entities"])
add("E07", "Ошибка: сущности соединены напрямую", "er_diagram", "test", "Под углом (примерно 15°)",
    er("Customer", "", "Cart", [("name", 0, "top", 0), ("total", 1, "bottom", 0)], direct=True),
    defect="Customer и Cart соединены линией без ромба", expected=["direct_entity_link"])


# ---------------- drawing ----------------
def border(n, tx, ty):
    """Point on the border of node n in the direction of (tx, ty)."""
    hw, hh = SIZE[n["shape"]]
    dx, dy = tx - n["x"], ty - n["y"]
    if dx == 0 and dy == 0:
        return n["x"], n["y"]
    if n["shape"] == "rectangle":
        s = min(hw / abs(dx) if dx else 1e9, hh / abs(dy) if dy else 1e9)
    elif n["shape"] == "diamond":
        s = 1 / (abs(dx) / hw + abs(dy) / hh)
    else:
        s = 1 / math.sqrt((dx / hw) ** 2 + (dy / hh) ** 2)
    return n["x"] + dx * s, n["y"] + dy * s


def svg(d):
    L = d["layout"]
    by = {n["label"]: n for n in L["nodes"]}
    out = [f'<svg viewBox="0 0 {L["w"]} {L["h"]}" xmlns="http://www.w3.org/2000/svg" class="dia">',
           '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" markerHeight="9" '
           'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10" fill="none" stroke="#1d1d1f" stroke-width="1.6"/></marker></defs>']
    for e in L["edges"]:
        a, b = by[e["a"]], by[e["b"]]
        x1, y1 = border(a, b["x"], b["y"])
        x2, y2 = border(b, a["x"], a["y"])
        m = ' marker-end="url(#ah)"' if e["arrow"] else ""
        out.append(f'<line x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" y2="{y2:.0f}" class="ln"{m}/>')
        if e["label"]:
            lx, ly = (x1 + x2) / 2, (y1 + y2) / 2
            if abs(x2 - x1) < 5:
                out.append(f'<text x="{lx + 10:.0f}" y="{ly + 4:.0f}" class="el">{html.escape(e["label"])}</text>')
            else:
                out.append(f'<text x="{lx:.0f}" y="{ly - 8:.0f}" class="el" text-anchor="middle">{html.escape(e["label"])}</text>')
    if L["dangling"]:
        n = by[L["dangling"][0]]
        x1, y1 = border(n, n["x"] + 100, n["y"])
        out.append(f'<line x1="{x1:.0f}" y1="{y1:.0f}" x2="{x1 + 120:.0f}" y2="{y1 + 30:.0f}" class="ln bad" marker-end="url(#ah)"/>')
    for n in L["nodes"]:
        hw, hh = SIZE[n["shape"]]
        x, y = n["x"], n["y"]
        if n["shape"] == "rectangle":
            out.append(f'<rect x="{x - hw}" y="{y - hh}" width="{2 * hw}" height="{2 * hh}" class="sh"/>')
        elif n["shape"] == "diamond":
            out.append(f'<polygon points="{x},{y - hh} {x + hw},{y} {x},{y + hh} {x - hw},{y}" class="sh"/>')
        else:
            out.append(f'<ellipse cx="{x}" cy="{y}" rx="{hw}" ry="{hh}" class="sh"/>')
        fs = 17 if len(n["label"]) <= 12 else 14
        out.append(f'<text x="{x}" y="{y + 4}" text-anchor="middle" class="tx" font-size="{fs}">{html.escape(n["label"])}</text>')
    out.append("</svg>")
    return "\n".join(out)


def ground_truth(d):
    L = d["layout"]
    shapes = [{"label": n["label"], "shape_type": "ellipse" if n["shape"] == "attr" else n["shape"], "bbox": None}
              for n in L["nodes"]]
    edges = [[e["a"], e["b"]] for e in L["edges"]]
    return {"image": f"{d['id']}.jpg", "diagram_type": d["kind"], "split": d["split"],
            "shapes": shapes, "edges": edges,
            "edge_labels": {f"{e['a']}->{e['b']}": e["label"] for e in L["edges"] if e["label"]},
            "defect": d["defect"] or "none", "expected_issue": d["expected"],
            "has_dangling_connector": bool(L["dangling"]),
            "photo_condition": d["photo"],
            "note": "bbox is filled in after the photo is taken"}


def main():
    gt_dir = OUT
    os.makedirs(gt_dir, exist_ok=True)
    for d in D:
        with open(os.path.join(gt_dir, d["id"] + ".json"), "w", encoding="utf-8") as f:
            json.dump(ground_truth(d), f, ensure_ascii=False, indent=2)

    cards = []
    for d in D:
        kind = "Flowchart" if d["kind"] == "flowchart" else "ER-диаграмма"
        status = (f'<div class="err"><b>Ошибка специально:</b> {html.escape(d["defect"])}</div>'
                  if d["defect"] else '<div class="ok">Правильная диаграмма</div>')
        hint = f'<div class="hint">✎ {html.escape(d["hint"])}</div>' if d["hint"] else ""
        cards.append(f'''<section class="card">
  <header><span class="id">{d["id"]}</span><span class="title">{html.escape(d["title"])}</span><span class="kind">{kind}</span></header>
  {status}
  <div class="pic">{svg(d)}</div>
  <div class="meta"><span>📷 {html.escape(d["photo"])}</span><span>Файл: <code>{d["id"]}.jpg</code></span></div>
  {hint}
</section>''')

    page = f'''<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Рукописные тестовые диаграммы</title>
<meta name="claude:search" content="Printable sheet of 16 diagram templates to redraw by hand and photograph: flowcharts and Chen ER diagrams about an online shop, some with deliberate notation errors. Each card shows the diagram, whether it contains an error, and how to photograph it. A test-set drawing guide for handwritten diagram recognition.">
<style>
:root {{ color-scheme:light; --ink:#1d1d1f; --muted:#6e6e73; --line:#d2d2d7; --bg:#fafaf7; --red:#c0392b; --green:#2e7d4f; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font:15px/1.5 -apple-system, "Segoe UI", Roboto, sans-serif; color:var(--ink); background:var(--bg); }}
main {{ max-width:1100px; margin:0 auto; padding:32px 20px 60px; }}
h1 {{ font-size:26px; margin:0 0 6px; }}
.lead {{ color:var(--muted); margin:0 0 20px; }}
.rules {{ background:#fff; border:1px solid var(--line); border-radius:10px; padding:16px 20px; margin-bottom:28px; }}
.rules h2 {{ font-size:16px; margin:0 0 8px; }}
.rules ol {{ margin:0; padding-left:20px; }}
.rules li {{ margin:3px 0; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(440px, 1fr)); gap:18px; }}
.card {{ background:#fff; border:1px solid var(--line); border-radius:10px; padding:14px 16px; break-inside:avoid; page-break-inside:avoid; }}
.card header {{ display:flex; align-items:baseline; gap:10px; margin-bottom:6px; }}
.id {{ font-weight:700; font-size:18px; }}
.title {{ flex:1; font-weight:600; }}
.kind {{ font-size:12px; color:var(--muted); border:1px solid var(--line); border-radius:20px; padding:1px 8px; white-space:nowrap; }}
.ok {{ color:var(--green); font-size:13px; }}
.err {{ color:var(--red); font-size:13px; }}
.pic {{ margin:8px 0; }}
.dia {{ width:100%; max-width:480px; height:auto; display:block; margin:0 auto; }}
.sh {{ fill:#fff; stroke:var(--ink); stroke-width:1.8; }}
.ln {{ stroke:var(--ink); stroke-width:1.8; }}
.ln.bad {{ stroke:var(--red); stroke-dasharray:0; }}
.tx {{ fill:var(--ink); font-family:-apple-system,"Segoe UI",Roboto,Arial,sans-serif; }}
.el {{ fill:var(--ink); font-size:15px; font-weight:600; font-family:-apple-system,"Segoe UI",Roboto,Arial,sans-serif; }}
.meta {{ display:flex; flex-wrap:wrap; justify-content:space-between; gap:6px; font-size:13px; color:var(--muted); }}
.hint {{ font-size:13px; margin-top:4px; }}
code {{ background:#f2f2f0; padding:0 4px; border-radius:4px; }}
@media print {{ body {{ background:#fff; }} .grid {{ grid-template-columns:1fr 1fr; }} .card {{ border-color:#999; }} }}
</style></head><body><main>
<h1>Рукописные тестовые диаграммы — 16 штук</h1>
<p class="lead">Тема: интернет-магазин. 9 flowchart’ов и 7 ER-диаграмм, из них 7 — с намеренной ошибкой. Перерисуй каждую от руки и сфотографируй.</p>
<div class="rules"><h2>Как рисовать и фотографировать</h2><ol>
<li>Одна диаграмма — один лист A4. Белая бумага без клеток и линеек.</li>
<li>Тёмная ручка или фломастер, линии толще обычной ручки.</li>
<li>Перерисуй <b>своим почерком</b>, не копируй идеально. Расположение может немного отличаться — главное, те же фигуры, надписи и соединения.</li>
<li>Стрелки рисуй с наконечником «галочкой» (V). В ER-диаграммах линии <b>без</b> стрелок.</li>
<li>Не пиши номер (F01 и т. д.) на листе — его увидит распознавание текста. Вместо этого назови файл фото так, как указано на карточке, или просто пришли фото в этом же порядке.</li>
<li>Фотографируй по подсказке 📷 на карточке. Лист должен быть виден целиком.</li>
<li>Ошибки рисуй именно так, как описано красным, — больше ничего не меняй.</li>
</ol></div>
<div class="grid">
{"".join(cards)}
</div>
</main></body></html>'''
    with open(os.path.join(OUT, "drawing_sheet.html"), "w", encoding="utf-8") as f:
        f.write(page)
    print(len(D), "diagrams")


if __name__ == "__main__":
    main()
