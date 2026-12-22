"""Wykresy Plotly: interaktywne (zoom, najechanie, klik w legendę ukrywa serię) i animowane."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

GRAY = "#b4b4b4"
BENCH_COLORS = {"równe wagi": "#f47230", "WIG20": "#00b894"}
SCENARIO_COLORS = ["#257de0", "#6a4ce2", "#ee7fac", "#f2a600", "#008a17", "#ec4647"]
TICKS = [10, 25, 50, 100, 200, 500, 1000, 2000, 5000, 10000]


def colors_for(names):
    """Kolor idzie za nazwą: poprzeczki mają stałe, scenariusze kolejne z palety."""
    out, i = {}, 0
    for n in names:
        if n in BENCH_COLORS:
            out[n] = BENCH_COLORS[n]
        else:
            out[n] = SCENARIO_COLORS[i % len(SCENARIO_COLORS)]
            i += 1
    return out


def _layout(fig, title, log, y_range=None, y_title="wartość konta ze 100 zł"):
    fig.update_layout(
        title=dict(text=title, x=0.01), template="plotly_white", height=560,
        hovermode="x unified", legend=dict(orientation="h", y=-0.12),
        margin=dict(l=60, r=20, t=60, b=40),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(title=y_title, gridcolor="#e6e6e6")
    if log:
        fig.update_yaxes(type="log", tickvals=TICKS, ticktext=[str(t) for t in TICKS])
    if y_range is not None:
        fig.update_yaxes(range=y_range, autorange=False)
    return fig


def equity_chart(lines, variants=None, log=True, title="", until=None, y_title="wartość konta ze 100 zł"):
    """
    lines: {nazwa: seria wartości konta}, variants: {nazwa: seria} rysowane na szaro.
    until: data - pokazuje dane tylko do niej (pokaz krok po kroku), osie zostają stałe.
    """
    variants = variants or {}
    colors = colors_for(lines)
    fig = go.Figure()
    for i, (name, s) in enumerate(variants.items()):
        s = s if until is None else s.loc[:until]
        fig.add_trace(go.Scatter(x=s.index, y=s, mode="lines", line=dict(color=GRAY, width=0.8),
                                 opacity=0.6, name="warianty", legendgroup="warianty",
                                 showlegend=i == 0, hoverinfo="skip"))
    for name, s in lines.items():
        s = s if until is None else s.loc[:until]
        fig.add_trace(go.Scatter(x=s.index, y=s, mode="lines", name=name,
                                 line=dict(color=colors[name], width=2),
                                 hovertemplate="%{y:.0f} zł"))
    if until is not None:
        everything = list(lines.values()) + list(variants.values())
        fig.update_xaxes(range=[min(s.index[0] for s in everything), max(s.index[-1] for s in everything)])
        fig.add_vline(x=until, line=dict(color="#666666", width=1, dash="dot"))
        return _layout(fig, title, log, _y_range(everything, log), y_title)
    return _layout(fig, title, log, y_title=y_title)


def _y_range(series, log):
    lo = min(s.min() for s in series)
    hi = max(s.max() for s in series)
    if log:
        return [np.log10(lo * 0.9), np.log10(hi * 1.1)]
    return [lo * 0.95, hi * 1.05]


def animated_chart(lines, log=True, title="", frames=120, speed_ms=60):
    """Linie rosną od startu do końca; przycisk ▶ i suwak dat."""
    df = pd.DataFrame(lines).sort_index().ffill()
    colors = colors_for(lines)
    steps = np.unique(np.linspace(1, len(df), min(frames, len(df))).astype(int))

    def traces(k):
        part = df.iloc[:k]
        return [go.Scatter(x=part.index, y=part[c], mode="lines", name=c,
                           line=dict(color=colors[c], width=2), hovertemplate="%{y:.0f} zł")
                for c in df.columns]

    fig = go.Figure(data=traces(steps[0]),
                    frames=[go.Frame(data=traces(k), name=str(k)) for k in steps])
    fig.update_xaxes(range=[df.index[0], df.index[-1]])
    play = dict(frame=dict(duration=speed_ms, redraw=False), transition=dict(duration=0),
                fromcurrent=True, mode="immediate")
    fig.update_layout(
        updatemenus=[dict(type="buttons", direction="left", x=0, y=1.12, xanchor="left", buttons=[
            dict(label="▶ start", method="animate", args=[None, play]),
            dict(label="⏸ pauza", method="animate",
                 args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
        ])],
        sliders=[dict(x=0, len=1, y=-0.05, currentvalue=dict(prefix="do: "), steps=[
            dict(label=str(df.index[k - 1].date()), method="animate",
                 args=[[str(k)], dict(frame=dict(duration=0, redraw=False), mode="immediate")])
            for k in steps])],
    )
    fig = _layout(fig, title, log, _y_range([df[c].dropna() for c in df.columns], log))
    fig.update_layout(legend=dict(orientation="h", y=-0.25), height=620)
    return fig
