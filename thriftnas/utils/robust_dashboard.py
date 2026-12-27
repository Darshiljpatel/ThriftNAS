"""Standalone CPU demo and reusable dashboard for the Gradio application."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from thriftnas.utils.robust_inference import POLICIES, REPORT, load_predictor


NAMES = {"single": "One view", "always": "Always three", "adaptive": "Adaptive"}
COLORS = {"single": "#38589e", "always": "#ab5732", "adaptive": "#00796b"}
TEAM_REPORTS = {
    "Darshil · refined blur model": REPORT,
    "Priyansh · balanced overlap model": REPORT.parent.parent / "benchmark_b/report.json",
}


def performance_plot(report):
    fig = Figure(figsize=(8, 3.8), layout="constrained")
    ax = fig.subplots()
    for policy in POLICIES:
        row = report["results"][policy]
        x, y = row["mean_ms"], row["pair"] * 100
        ax.scatter(x, y, s=100, color=COLORS[policy], zorder=3, label=NAMES[policy])
        ax.annotate(f"{y:.1f}%", (x, y), xytext=(0, 10 if policy != "adaptive" else -18),
                    textcoords="offset points", ha="center", color=COLORS[policy])
    limit = report["results"]["single"]["mean_ms"] * 1.5
    ax.axvline(limit, color="#7b8794", linestyle="--", label="1.5× time budget")
    ax.grid(alpha=.2)
    ax.margins(x=.15, y=.35)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(xlabel="Mean CPU time per image (ms)", ylabel="Both labels correct (%)",
           title="Pair recognition and CPU time on development images")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=4, frameon=False)
    return fig


def summary(report):
    rows = report["results"]
    a, s = rows["adaptive"], rows["single"]
    delta = (a["pair"] - s["pair"]) * 100
    ratio = a["mean_ms"] / s["mean_ms"]
    default = report["default"]
    guardrails = report.get("meets_guardrails", {}).get(default)
    warning = ("**Development only.** The selected policy missed the clean accuracy "
               "or extra-label target.\n\n" if guardrails is False else "")
    return (
        warning +
        f"**Default · {NAMES[report['default']]}**  \n"
        f"Adaptive changed pair exact match by **{delta:+.2f} percentage points** "
        f"at **{ratio:.2f}×** the mean time of one view. "
        f"It requested extra views for **{a['retry_rate']:.1%}** of images.\n\n"
        f"Calibrated on {report['calibration_count']:,} development images. "
        f"Compared on {report['comparison_count']:,} separate development images. "
        f"Timed on {report['timed']} images per policy, one CPU thread. "
        "Pairs include transparent blends and synthetic opaque masks."
    )


def performance_table(report):
    columns = ["Policy", "Clean", "Blur", "Blend", "Opaque", "Blurred pair",
               "Extra labels", "Mean ms", "Median ms", "P95 ms", "Saved vs always"]
    values = []
    for policy in POLICIES:
        row = report["results"][policy]
        values.append([NAMES[policy],
                       *(f"{row[k]:.1%}" for k in ("clean", "blur", "transparent",
                                                 "solid", "blurred_pair", "extra")),
                       *(f"{row[k]:.2f}" for k in ("mean_ms", "median_ms", "p95_ms")),
                       f"{row['savings_vs_always']:+.1%}"])
    return columns, values


def render_input(first, second, opacity, sigma, placement="blend"):
    """Generate a visible test input before prediction. No source labels are used.

    placement "left" or "right" puts the overlay in front as an opaque ellipse.
    """
    image = ImageOps.exif_transpose(first).convert("RGB")
    if second is not None:
        other = ImageOps.exif_transpose(second).convert("RGB")
        if placement == "blend":
            image = Image.blend(image, ImageOps.fit(other, image.size), opacity)
        else:
            side = max(1, round(min(image.size) * .62))
            mask = Image.new("L", (side, side))
            ImageDraw.Draw(mask).ellipse((0, 0, side - 1, side - 1), fill=255)
            x = 0 if placement == "left" else image.width - side
            image.paste(ImageOps.fit(other, (side, side)), (x, (image.height - side) // 2), mask)
    if sigma:
        image = image.filter(ImageFilter.GaussianBlur(sigma * min(image.size) / 32))
    return image


def build_dashboard(report_path=None, explain=None):
    """Call inside gr.Blocks or a gr.Tab. The report pins the model checksum.

    An optional explanation callback receives the selected model, rendered image
    and existing prediction result.
    """
    import gradio as gr

    paths = TEAM_REPORTS if report_path is None else {"Selected checkpoint": Path(report_path)}
    paths = {name: path for name, path in paths.items() if path.is_file()}
    if not paths:
        gr.Markdown("**Robust model unavailable.** No benchmark report found.")
        return
    reports = {name: json.loads(path.read_text(encoding="utf-8"))
               for name, path in paths.items()}
    initial = next(iter(paths))

    def classify(first, second, opacity, sigma, policy, placement, model_name,
                 compare, show_heatmaps):
        if first is None:
            raise gr.Error("Choose a primary image first.")
        image = render_input(first, second, opacity, sigma, placement)
        try:
            predictor = load_predictor(paths[model_name])
            result = predictor.predict(image, policy)
            text = describe(result, model_name, predictor.policies[policy]["threshold"])
            if compare:
                for name, path in paths.items():
                    if name != model_name:
                        other = load_predictor(path)
                        text += "\n\n" + describe(other.predict(image, policy), name,
                                                  other.policies[policy]["threshold"])
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            raise gr.Error(f"Recognition failed. {exc}") from exc
        outputs = (image, result["scores"], text)
        if explain is not None:
            outputs += explain(predictor.model, image, result, show_heatmaps)
        return outputs

    def describe(result, model_name, threshold):
        messages = {"uncertain": "Uncertain · try a clearer image",
                    "ambiguous": "Ambiguous · more than two labels passed"}
        text = messages.get(result["status"], " + ".join(result["labels"]))
        return (
            f"**{model_name}** · {text}  \n"
            f"{result['views']} view(s) · {result['latency_ms']:.1f} ms CPU · "
            f"threshold {threshold:.2f}"
        )

    def benchmark_panel(name):
        report = reports[name]
        _, values = performance_table(report)
        return (report["default"], "## Development benchmark\n" + summary(report),
                performance_plot(report), values, f"Checkpoint `{report['checkpoint']}`.")

    gr.Markdown("## ThriftNAS · Adaptive recognition\n"
                "Upload a scene or blend two images. Scores are independent across ten CIFAR-10 classes.")
    with gr.Row():
        model_name = gr.Dropdown(list(paths), value=initial, label="Model")
        compare = gr.Checkbox(label="Compare both models on this image",
                              visible=len(paths) > 1)
        show_heatmaps = gr.Checkbox(label="Generate Grad-CAM", visible=explain is not None)
    with gr.Row():
        first = gr.Image(type="pil", label="Primary image", height=180)
        second = gr.Image(type="pil", label="Optional overlay", height=180)
        preview = gr.Image(type="pil", label="Image sent to classifier", interactive=False,
                           height=180, format="png")
    with gr.Row():
        placement = gr.Radio([("Transparent blend", "blend"), ("Opaque, left", "left"),
                              ("Opaque, right", "right")], value="blend", label="Overlay placement")
        opacity = gr.Slider(0, 1, value=.5, step=.05, label="Blend opacity")
        sigma = gr.Slider(0, 2, value=0, step=.1, label="Blur at 32 px scale")
        policy = gr.Radio([(NAMES[k], k) for k in POLICIES], value=reports[initial]["default"],
                          label="Inference policy")
    run = gr.Button("Recognize objects", variant="primary")
    with gr.Row():
        outcome = gr.Markdown("Run recognition to see accepted labels and latency.")
        scores = gr.Label(num_top_classes=3, label="Highest scores · candidates only")
    outputs = [preview, scores, outcome]
    if explain is not None:
        original = gr.Label(num_top_classes=3, label="Original single-label model")
        gallery = gr.Gallery(label="Grad-CAM for the selected model", columns=2, format="png")
        note = gr.Markdown()
        outputs.extend([original, gallery, note])
    run.click(classify, [first, second, opacity, sigma, policy, placement,
                         model_name, compare, show_heatmaps], outputs)
    _, heading, figure, values, checkpoint = benchmark_panel(initial)
    benchmark_heading = gr.Markdown(heading)
    plot = gr.Plot(value=figure, show_label=False)
    headers, _ = performance_table(reports[initial])
    table = gr.Dataframe(headers=headers, value=values, interactive=False, wrap=True)
    gr.Markdown("Image columns show exact label matches. Extra labels counts single images "
                "with multiple classes above threshold. Savings compare mean CPU time with "
                "always using three views.")
    checkpoint_text = gr.Markdown(checkpoint)
    model_name.change(benchmark_panel, [model_name],
                      [policy, benchmark_heading, plot, table, checkpoint_text])
    return classify


def create_app(report_path=None):
    import gradio as gr

    with gr.Blocks(title="ThriftNAS · Adaptive recognition", analytics_enabled=False) as app:
        build_dashboard(report_path)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args()
    create_app(args.report).launch(server_name="127.0.0.1", server_port=args.port, share=False)
