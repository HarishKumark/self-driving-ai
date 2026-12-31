import argparse
import json
from html import escape
from pathlib import Path


METRICS = (
    ("collision_rate", "Collision rate", True),
    ("mean_route_completion", "Mean route completion", True),
    ("mean_reward", "Mean episode reward", False),
    ("success_rate", "Success rate", True),
)
COLORS = {"idm": "#2259ac", "independent": "#994717", "ppo": "#23784d"}


def comparison_svg(reports):
    height = 86 + 4 * (60 + len(reports) * 36)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="{height}" role="img">',
        '<title>MetaDrive driving policy comparison</title>',
        '<style>text{font:16px sans-serif;fill:#162438}.heading{font:bold 24px sans-serif}'
        '.metric{font:bold 17px sans-serif}</style>',
        f'<rect width="760" height="{height}" fill="#f5f7fa"/>',
        '<text class="heading" x="28" y="38">MetaDrive driving policy comparison</text>',
        f'<text x="28" y="65">{len(reports[0]["seeds"])} matched '
        f'{escape(reports[0]["split"])} scenarios per policy</text>',
    ]
    y = 95
    for key, label, percent in METRICS:
        values = [report[key] for report in reports]
        low = min(0, *values)
        high = max(1, *values)
        scale = 460 / (high - low)
        origin = 155 - low * scale
        parts.append(f'<text class="metric" x="28" y="{y + 18}">{label}</text>')
        first_row = y + 30
        y = first_row
        for report, value in zip(reports, values, strict=True):
            policy = report.get("label", report["policy"])
            color = COLORS.get(report["policy"], "#536171")
            x = origin + min(value, 0) * scale
            formatted = f"{value:.1%}" if percent else f"{value:.2f}"
            parts.extend([
                f'<text x="28" y="{y + 18}">{escape(policy)}</text>',
                f'<rect x="155" y="{y}" width="460" height="24" rx="3" fill="#e1e7ee"/>',
                f'<rect x="{x:.2f}" y="{y}" width="{abs(value) * scale:.2f}" height="24" fill="{color}"/>',
                f'<text x="634" y="{y + 18}">{formatted}</text>',
            ])
            y += 36
        parts.append(f'<path d="M {origin:.2f} {first_row} V {y - 12}" stroke="#536171"/>')
        y += 30
    return "\n".join([*parts, "</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description="Generate a comparison chart for matched evaluation runs.")
    parser.add_argument("summaries", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels", nargs="+", help="One display name per summary, in input order")
    args = parser.parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.summaries]
    if any(report["seeds"] != reports[0]["seeds"] or report["split"] != reports[0]["split"]
           or report["environment"] != reports[0]["environment"] for report in reports[1:]):
        parser.error("All summaries must use the same split, seeds, and environment")
    if args.labels:
        if len(args.labels) != len(reports):
            parser.error("Provide one label per summary")
        for report, label in zip(reports, args.labels, strict=True):
            report["label"] = label
    args.output.write_text(comparison_svg(reports), encoding="utf-8")


if __name__ == "__main__":
    main()
