from html import escape

from shiny import ui

from story import EXAMPLES, HOURS, peak_hour, profile

BLUE, ORANGE, TEAL, RED, PURPLE = "#2C7FB8", "#F28E2B", "#2A9D8F", "#D1495B", "#7A5195"
GREY, INK = "#6B7280", "#111827"
COLORS = {"tabpfn": PURPLE, "matched": ORANGE, "full": BLUE, "calendar": GREY}


def svg(width, height, parts, description):
    return ui.HTML(f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape(description)}">'
                   + "".join(parts) + "</svg>")


def text(x, y, value, size=13, anchor="middle", color=GREY, weight=400):
    return (f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" '
            f'font-size="{size}" font-weight="{weight}">{escape(str(value))}</text>')


def line(x, y, x2, y2, color="#E5E7EB", dash="none"):
    return f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-dasharray="{dash}"/>'


def curve(values, x, y, color, dash="none", dots=False):
    points, markers = [], []
    high = max(v for v in values if v is not None)
    for i, v in enumerate(values):
        if v is None:
            continue
        cmd = "L" if i and values[i-1] is not None else "M"
        points.append(f"{cmd}{x(i):.2f} {y(v):.2f}")
        if dots or v == high:
            markers.append(f'<circle cx="{x(i)}" cy="{y(v)}" r="{3 if dots else 4}" fill="{color}" stroke="white"/>')
    path = " ".join(points)
    return (f'<path d="{path}" fill="none" stroke="{color}" stroke-width="3" '
            f'stroke-linejoin="round" stroke-dasharray="{dash}"/>' + "".join(markers))


def seasonal(days):
    def x(i): return 52 + i * 21
    def y(v): return 210 - (v - 600) * .136

    g = []
    for v in range(600, 1801, 300):
        g.extend([line(x(0), y(v), x(23), y(v)), text(42, y(v)+4, f"{v:,}", 12, "end")])
    g.extend(text(x(h-1), 230, h) for h in (1, 4, 8, 12, 15, 18, 21, 24))
    labels = []
    for season, months, color in [("Winter", (12, 1, 2), BLUE), ("Summer", (6, 7, 8), ORANGE)]:
        values = profile([d for d in days if d.date.month in months])
        h = peak_hour(values)
        a, b = x(h-1), y(values[h-1])
        labels.append(f"{season} · hour {h}")
        g.extend([line(a, b, a, 210, color, "3 4"), curve(values, x, y, color),
                  text(a, b-16, labels[-1], 15, color=INK, weight=650)])
    return svg(555, 240, g, "Average demand peaks. " + ". ".join(labels))


def sentence(subject, noun, choice, focus):
    g = []
    for start, height, share, color in [(170, 6, 1-focus/100, BLUE), (500, 58, focus/100, ORANGE)]:
        g.append(f'<path d="M{start} 97 C{start} {height} 712 {height} 712 97" stroke="{color}" '
                 f'stroke-linecap="round" stroke-width="{1+15*share}" fill="none" opacity="{.22+.78*share}"/>')
        cx, cy = (start+712)/2, 24.25+.75*height
        g.append(f'<rect x="{cx-30}" y="{cy-13}" width="60" height="26" rx="8" fill="white"/>')
        g.append(text(cx, cy+6, f"{share:.0%}", 17, color=INK, weight=700))
    for x, word, width, fill in [(55, "The", 0, ""), (170, subject, 108, "#DCEAF7"), (280, "to", 0, ""),
                                 (368, "the", 0, ""), (500, noun, 160, "#FCE8D5"), (712, choice, 136, "#E9E1F2")]:
        if width:
            g.append(f'<rect x="{x-width/2}" y="100" width="{width}" height="44" rx="5" fill="{fill}"/>')
        g.append(text(x, 129, word, 23, color=INK, weight=700 if width else 400))
    for x, label in [(170, "Subject"), (500, "Nearby noun"), (712, "Next word")]:
        g.append(text(x, 166, label, 16))
    return svg(800, 176, g, f"The {subject} to the {noun}. Predicted verb {choice}.")


def votes(weights, totals):
    g = [text(4, 18, "PAST DAYS", anchor="start", weight=600), text(305, 18, "ATTENTION", weight=600),
         text(536, 18, "PEAK HOUR", anchor="start", weight=600)]
    colors = {8: BLUE, 18: ORANGE, 21: PURPLE}
    for i, ((temp, off, hour), weight) in enumerate(zip(EXAMPLES, weights)):
        y, z = 57+i*58, 67+list(totals).index(hour)*77
        color = colors[hour]
        g.extend([f'<path d="M194 {y} H256 M354 {y} C440 {y} 447 {z} 532 {z}" fill="none" '
                  f'stroke="{color}" opacity="{.35+.55*weight}" stroke-width="{1+31*weight}"/>',
                  f'<rect x="2" y="{y-21}" width="192" height="42" rx="4" fill="white" stroke="{color}"/>',
                  text(14, y+5, f"{temp}°F", 16, "start", INK, 600),
                  text(68, y+5, "Day off" if off else "Workday", 15, "start", INK),
                  text(180, y+5, f"H{hour}", 15, "end", INK, 600),
                  text(305, y+6, f"{weight:.1%}", 19, color=INK, weight=650)])
    for j, (hour, share) in enumerate(totals.items()):
        y = 67+j*77
        g.extend([text(541, y, f"Hour {hour}", 16, "start", INK, 550),
                  text(699, y, f"{share:.1%}", 18, "end", INK, 650),
                  f'<rect x="541" y="{y+10}" width="158" height="7" rx="3" fill="#E5E7EB"/>',
                  f'<rect x="541" y="{y+10}" width="{158*share}" height="7" rx="3" fill="{colors[hour]}"/>'])
    return svg(706, 269, g, "Attention from four past days to three possible peak hours")


def hourly(series, title, tips, *, low=0, high=1, actual=None, bars=False, small=False, raw=False):
    width, bottom = (460, 206) if small else (976, 245)
    left = 48
    step = (width-left-8) / 24

    def x(i): return left + step*(i+.5)
    def y(value): return bottom - (bottom-24)*(value-low)/(high-low)

    g = []
    for i in range(5):
        value = low + (high-low)*i/4
        label = f"{value:.0%}" if high <= 1 else f"{value:,.0f}"
        g.extend([line(left, y(value), width-4, y(value)), text(left-6, y(value)+4, label, 12, "end")])
    for h in HOURS:
        if not small or h in (1, 4, 8, 12, 16, 20, 24):
            g.append(text(x(h-1), bottom+20, h))
    if actual:
        a = x(actual-1)
        g.extend([line(a, 18, a, bottom, RED, "4 3"),
                  text(min(a, width-40), 13, f"Actual · {actual}", 13, color=RED, weight=650)])
    for values, color, dash in series:
        if bars:
            for i, v in enumerate(values):
                g.append(f'<rect x="{x(i)-step*.4}" y="{y(v)}" width="{step*.8}" height="{bottom-y(v)}" rx="2" fill="{color}"/>')
        else:
            g.append(curve(values, x, y, color, dash, raw))
    g.append(text((width+left)/2, bottom+40, "Hour of day"))
    hits = [ui.span(ui.span(tip, class_="tooltip-text"), tabindex="0", class_="hit") for tip in tips]
    overlay = ui.div(*hits, class_="hit-grid", style=f"left:{left/width:.3%};right:{8/width:.3%};bottom:{45/(bottom+45):.3%}")
    return ui.div(svg(width, bottom+45, g, title), overlay, class_="plot small-plot" if small else "plot wide-plot")
