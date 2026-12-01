#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape
from pathlib import Path


PROGRAMS = {
    "pi": "task1_pi",
    "hull": "task2_hull",
    "dirichlet": "task3_dirichlet",
    "option": "task4_option",
}
FLAGS = ["-std=c17", "-O3", "-fopenmp"]
LINK_FLAGS = ["-lm"]
KEYS = ["task", "case", "size", "method", "threads"]
COLORS = ["#255DA8", "#087D75", "#B65321", "#7547A7", "#69581A", "#A73665"]


@dataclass
class Case:
    task: str
    name: str
    size: int
    args: tuple = ()
    input_file: Path = None

    def label(self, method):
        n = number(self.size)
        if self.task == "pi":
            return f"{n} точек"
        if self.task == "hull":
            return f"{'Квадрат' if self.name == 'square' else 'Парабола'}, {n}"
        if self.task == "dirichlet":
            return f"n={n}, блок {self.name[5:]}"
        return f"{'MCG59' if method == 'mcg59' else 'Соболь'}, {n}"


def number(value):
    return f"{value:,}".replace(",", " ")


def cpu_count():
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def cpu_name():
    info = Path("/proc/cpuinfo")
    if info.is_file():
        data = info.read_text(encoding="utf-8", errors="replace")
        for key in ("model name", "Hardware"):
            for line in data.splitlines():
                if line.partition(":")[0].strip() == key:
                    return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def parse_threads(text):
    try:
        values = [int(value) for value in text.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("Укажите числа через запятую, например 1,2,4,8.") from error
    if any(value < 1 for value in values):
        raise argparse.ArgumentTypeError("Число потоков должно быть положительным.")
    return sorted({1, *values})


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Ожидается положительное целое число.")
    return n


def arguments():
    parser = argparse.ArgumentParser(description="Последовательные замеры четырёх задач OpenMP.")
    parser.add_argument("--sources", type=Path, default=Path(__file__).resolve().parent,
                        help="папка с четырьмя файлами .c (по умолчанию рядом со скриптом)")
    parser.add_argument("--output", type=Path, default=Path("linux-results"),
                        help="папка, внутри которой создаётся отдельный каталог каждого прогона")
    parser.add_argument("--threads", type=parse_threads, help="например 1,2,4,8. Поток 1 добавляется всегда")
    parser.add_argument("--repeats", type=positive, help="число зачётных прогонов. Обычно 5, в --quick 2")
    parser.add_argument("--cc", default=os.environ.get("CC", "gcc"),
                        help="путь к компилятору GCC или Clang с настроенным OpenMP")
    parser.add_argument("--quick", action="store_true", help="малые входы для проверки всей цепочки")
    return parser.parse_args()


def checked(command, **kwargs):
    result = subprocess.run(command, text=True, encoding="utf-8", errors="replace", **kwargs)
    if result.returncode:
        diagnostic = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"{shlex.join(map(str, command))}: код {result.returncode}\n{diagnostic}")
    return result


def compile_programs(compiler, source_dir, build_dir):
    binaries = {}
    for task, program in PROGRAMS.items():
        source = source_dir / (program + ".c")
        if not source.is_file():
            raise FileNotFoundError(f"Не найден исходник {source}")
        executable = build_dir / (program + (".exe" if os.name == "nt" else ""))
        print(f"Сборка {program}", flush=True)
        checked([compiler, *FLAGS, str(source), *LINK_FLAGS, "-o", str(executable)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        binaries[task] = executable
    return binaries


def run(binaries, case, threads, stdin=None, keep_output=True):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_THREAD_LIMIT=str(threads),
               OMP_DYNAMIC="FALSE", LC_ALL="C")
    command = [str(binaries[case.task]), *map(str, case.args)]
    options = dict(env=env, stdout=subprocess.PIPE if keep_output else subprocess.DEVNULL,
                   stderr=subprocess.PIPE)
    if case.input_file is not None:
        with case.input_file.open("rb") as stream:
            result = checked(command, stdin=stream, **options)
    else:
        result = checked(command, input=stdin, **options)
    stdout = result.stdout or ""
    metrics = {}
    for line in (stdout + "\n" + result.stderr).splitlines():
        key, separator, value = line.partition("=")
        if separator:
            metrics[key.strip()] = value.strip()
    return metrics, stdout


def require(condition, name):
    if not condition:
        raise RuntimeError(f"Проверка корректности не пройдена: {name}")


def check_task(binaries, task, threads):
    for p in threads:
        if task == "pi":
            values, _ = run(binaries, Case(task, "mc", 1000, (1000, 42)), p)
            require(values.get("hits") == "780", f"π, {p} потоков, ожидается 780 попаданий")
        elif task == "hull":
            points = "7\n0 0\n2 0\n2 2\n0 2\n1 1\n1 0\n0 0\n"
            _, result = run(binaries, Case(task, "square", 7), p, stdin=points)
            expected = [[0, 0], [2, 0], [2, 2], [0, 2]]
            lines = result.splitlines()
            require(bool(lines) and lines[0] == "4"
                    and [list(map(float, s.split())) for s in lines[1:]] == expected,
                    f"оболочка квадрата, {p} потоков")
        elif task == "dirichlet":
            case = Case(task, "poly", 16, (16, 5, 3, "1e-12", 20000, "poly"))
            values, _ = run(binaries, case, p)
            require(values["status"] == "converged" and float(values["max_exact_error"]) < 1e-8,
                    f"решатель Дирихле, {p} потоков")
        else:
            case = Case(task, "call", 65536, (65536, 100, 100, ".05", ".2", 1))
            values, _ = run(binaries, case, p)
            require(abs(float(values["black_scholes"]) - 10.4505835721856) < 1e-10
                    and float(values["mcg59_abs_error"]) < 0.35 and float(values["sobol_abs_error"]) < 0.015,
                    f"оценка колла, {p} потоков")
    print(f"Проверка {PROGRAMS[task]} пройдена", flush=True)


def make_points(folder, shape, n):
    path = folder / f"{shape}-{n}.txt"
    rng = random.Random(2026)
    with path.open("w", encoding="ascii", newline="\n") as out:
        out.write(f"{n}\n")
        if shape == "square":
            for _ in range(n):
                out.write(f"{rng.randrange(-10**9, 10**9)} {rng.randrange(-10**9, 10**9)}\n")
        else:
            first = -(n // 2)
            coords = list(range(first, first + n))
            rng.shuffle(coords)
            for x in coords:
                out.write(f"{x} {x*x}\n")
    return path


def option_case(n, multi=False, panels=128):
    if multi:
        args = ("multi", n, 100, 105, 100, ".05", ".2", ".27", 1, panels)
    else:
        args = (n, 100, 100, ".05", ".2", 1)
    return Case("option", "max_call" if multi else "call", n, args)


def cases(task, quick, work):
    if task == "pi":
        for n in ((60_000, 250_000, 1_000_000) if quick else (250_000, 5_000_000, 40_000_000)):
            yield Case(task, "mc", n, (n, 42))
    elif task == "hull":
        sizes = (5000, 20_000, 60_000) if quick else (20_000, 200_000, 1_500_000)
        for shape, n in [*(("square", n) for n in sizes), ("parabola", sizes[-1])]:
            yield Case(task, shape, n, input_file=make_points(work, shape, n))
    elif task == "dirichlet":
        sizes = ((33, 8), (65, 8), (65, 16), (129, 16), (257, 32)) if quick else (
            (65, 16), (257, 16), (257, 64), (513, 32), (1025, 64))
        for n, tile in sizes:
            yield Case(task, f"block{tile}", n, (n, tile, 0, 0, 30 if quick else 140, "sine"))
    else:
        for multi in (False, True):
            for n in ((2**14, 2**16, 2**18) if quick else (2**16, 2**20, 2**22)):
                yield option_case(n, multi)


def evaluate(binaries, case, threads):
    fields, _ = run(binaries, case, threads, keep_output=case.task != "hull")
    if case.task == "option":
        keys = {"mcg59": "mcg59_time_s", "sobol": "sobol_time_s"}
    else:
        method = {"pi": "mc", "hull": "total", "dirichlet": "wave"}[case.task]
        keys = {method: "time_s"}
    result = {name: float(fields[key]) for name, key in keys.items()}
    require(all(math.isfinite(t) and t > 0 for t in result.values()),
            f"положительное время, {case.task}/{case.name}/{case.size}, p={threads}")
    return result


def measure(binaries, case, threads, repeats):
    times = {}
    for p in threads:
        for method in evaluate(binaries, case, p):
            times[method, p] = []
    for repeat in range(repeats):
        order = threads if repeat % 2 == 0 else reversed(threads)
        for p in order:
            for method, seconds in evaluate(binaries, case, p).items():
                times[method, p].append(seconds)
    rows = []
    for (method, p), samples in times.items():
        median = statistics.median(samples)
        speedup = statistics.median(times[method, 1]) / median
        rows.append(dict(task=case.task, case=case.name, size=case.size, method=method, threads=p,
                         median_s=median, speedup=speedup, efficiency=speedup / p,
                         **{f"time_{i}_s": t for i, t in enumerate(samples, 1)}))
    return rows


def accuracy_runs(binaries, task, threads, quick):
    if task == "pi":
        for exponent in range(3, 7 if quick else 8):
            n = 10**exponent
            for seed in (42, 777):
                m, _ = run(binaries, Case(task, "mc", n, (n, seed)), threads)
                yield dict(task=task, samples=n, reference=math.pi, estimate_1=m["pi"],
                           abs_error_1=m["abs_error"], estimated_std_error=m["std_error"], seed=seed)
        return
    for exponent in range(10, 17 if quick else 23, 2):
        n = 2**exponent
        for multi in (False, True):
            panels = 128 if quick else 2048
            m, _ = run(binaries, option_case(n, multi, panels), threads)
            reference = "simpson_fine" if multi else "black_scholes"
            yield dict(task="max_call" if multi else "option", samples=n, reference=m[reference],
                       estimate_1=m["mcg59"], abs_error_1=m["mcg59_abs_error"], estimate_2=m["sobol"],
                       abs_error_2=m["sobol_abs_error"], seed=7777777,
                       quadrature_change=m.get("simpson_abs_difference", ""),
                       reference_panels=2 * panels if multi else "")


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        out = csv.DictWriter(file, fieldnames=fields)
        out.writeheader()
        out.writerows(rows)


def result_groups(rows):
    groups = {}
    for row in rows:
        key = tuple(row[field] for field in KEYS[:-1])
        groups.setdefault(key, []).append(row)
    return groups


def slide_tables(folder, groups):
    summaries = []
    curve = {}
    for task, case, method, display in (
        ("pi", "mc", "mc", "Число π"),
        ("hull", "square", "total", "Оболочка"),
        ("dirichlet", None, "wave", "Дирихле"),
        ("option", "call", "mcg59", "Колл MCG59"),
        ("option", "call", "sobol", "Колл Соболь"),
    ):
        key = max((k for k in groups if k[0] == task and (case is None or k[1] == case) and k[3] == method),
                  key=lambda k: k[2])
        series = groups[key]
        best = min(series, key=lambda row: (row["median_s"], row["threads"]))
        base = next(row for row in series if row["threads"] == 1)
        summaries.append(dict(label=display, task=task, size=key[2], case=key[1], method=method,
                              threads=best["threads"], time_1_ms=base["median_s"] * 1000,
                              time_p_ms=best["median_s"] * 1000, speedup=best["speedup"],
                              efficiency_pct=best["efficiency"] * 100))
        for row in series:
            curve.setdefault(row["threads"], {"threads": row["threads"]})[display] = row["speedup"]
    write_csv(folder / "slide_values.csv", list(summaries[0]), summaries)
    write_csv(folder / "slide_speedup.csv", ["threads", *[row["label"] for row in summaries]],
              [curve[p] for p in sorted(curve)])
    return summaries


def svg_text(x, y, text, size=16, color="#40546C", anchor="start", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" fill="{color}" '
            f'font-size="{size}" font-weight="{weight}">{escape(str(text))}</text>')


def svg_chart(path, title, labels, legend, panels, axis_label):
    width = 1160
    legend_rows = (len(legend) + 2) // 3
    chart_top = 54 + 32 * legend_rows
    panel_height = 233 if len(panels) > 1 else 340
    height = chart_top + len(panels) * panel_height + 33
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="DejaVu Sans, Arial, sans-serif">',
           f'<title>{escape(title)}</title>',
           '<rect width="100%" height="100%" fill="#FFFFFF"/>',
           svg_text(36, 37, title, 25, "#15263B", weight="bold")]
    for index, label in enumerate(legend):
        x, y = 38 + 370 * (index % 3), 68 + 29 * (index // 3)
        color = COLORS[index]
        svg.append(f'<line x1="{x}" y1="{y-5}" x2="{x+31}" y2="{y-5}" stroke="{color}" stroke-width="4"/>')
        svg.append(svg_text(x+41, y, label, 15))

    for index, (panel_name, series, log_scale) in enumerate(panels):
        top = chart_top + index * panel_height
        left, right = 105, width - 49
        high, low = top + 47, top + panel_height - 34
        xs = [left + 14 + i * (right - left - 28) / max(1, len(labels) - 1) for i in range(len(labels))]
        values = [v for group in series for v in group]
        if log_scale:
            values = [v for v in values if v > 0]
            if values:
                min_y, max_y = math.log10(min(values)) - .12, math.log10(max(values)) + .12
            else:
                min_y, max_y = -1, 0
            powers = range(math.ceil(min_y), math.floor(max_y) + 1)
            ticks = [10.0**k for k in powers[::max(1, math.ceil(len(powers) / 6))]]
            if len(ticks) < 2:
                ticks = [10**(min_y + (max_y - min_y) * (i + 1) / 4) for i in range(3)]
            transform = math.log10
        else:
            min_y, max_y = 0, max(values) * 1.10
            ticks = [max_y * i / 4 for i in range(5)]
            transform = float

        def ypos(value):
            return low - (transform(value) - min_y) * (low - high) / (max_y - min_y)

        svg.append(svg_text(36, top+20, panel_name, 19, "#15263B", weight="bold"))
        for tick in ticks:
            y = ypos(tick)
            svg.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="#D7E1E9"/>')
            svg.append(svg_text(left-11, y+5, f"{tick:.3g}".replace(".", ","), 14, anchor="end"))
        svg.append(f'<line x1="{left}" y1="{low}" x2="{right}" y2="{low}" stroke="#8095AA"/>')
        for x, label in zip(xs, labels):
            svg.append(svg_text(x, low+21, label, 14, anchor="middle"))
        for group, color in zip(series, COLORS):
            points = [(x, ypos(value)) for x, value in zip(xs, group) if value > 0 or not log_scale]
            if len(points) > 1:
                coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
                svg.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="3.2" fill="none"/>')
            svg.extend(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="{color}"/>' for x, y in points)
    svg.append(svg_text(width/2, height-11, axis_label, 15, anchor="middle"))
    svg.append("</svg>\n")
    path.write_text("\n".join(svg), encoding="utf-8")


def charts(folder, groups, accuracy):
    chart_dir = folder / "charts"
    chart_dir.mkdir()
    chart_specs = [
        ("pi", None, "pi_performance.svg", "Число π"),
        ("hull", None, "hull_performance.svg", "Выпуклая оболочка"),
        ("dirichlet", None, "dirichlet_performance.svg", "Задача Дирихле"),
        ("option", "call", "option_performance.svg", "Колл на одну акцию"),
        ("option", "max_call", "max_call_performance.svg", "Макс-колл на две акции"),
    ]
    for task, only_case, filename, title in chart_specs:
        subset = [(Case(task, case, size).label(method), series)
                  for (name, case, size, method), series in groups.items()
                  if name == task and (only_case is None or case == only_case)]
        labels = [row["threads"] for row in subset[0][1]]
        metrics = [("Время, мс · логарифмическая шкала", "median_s", 1000, True),
                   ("Ускорение T(1) / T(p)", "speedup", 1, False),
                   ("Эффективность, %", "efficiency", 100, False)]
        panels = [(label, [[factor * row[field] for row in series] for _, series in subset], log)
                  for label, field, factor, log in metrics]
        svg_chart(chart_dir / filename, title, labels, [legend for legend, _ in subset], panels, "Число потоков")
    for task, file, title in (
        ("pi", "pi_accuracy.svg", "Абсолютная ошибка оценки π"),
        ("option", "option_accuracy.svg", "Отклонение от формулы Блэка–Шоулса"),
        ("max_call", "max_call_accuracy.svg", "Отклонение от квадратуры Симпсона"),
    ):
        data = [row for row in accuracy if row["task"] == task]
        if task == "pi":
            a = [row for row in data if row["seed"] == 42]
            b = [row for row in data if row["seed"] == 777]
            labels = [number(row["samples"]) for row in a]
            legend = ["Ошибка, seed 42", "Ошибка, seed 777", "Ст. ошибка, seed 42"]
            values = [[float(row["abs_error_1"]) for row in a],
                      [float(row["abs_error_1"]) for row in b],
                      [float(row["estimated_std_error"]) for row in a]]
        else:
            labels = [number(row["samples"]) for row in data]
            legend = ["MCG59", "Соболь"]
            fields = ["abs_error_1", "abs_error_2"]
            if task == "max_call":
                legend.append("Разность сеток Симпсона")
                fields.append("quadrature_change")
            values = [[float(row[key]) for row in data] for key in fields]
        svg_chart(chart_dir / file, title, labels, legend,
                  [("Абсолютная ошибка · логарифмическая шкала", values, True)], "Число испытаний N")


def summary(folder, info, rows):
    text = [
        "# Замеры OpenMP",
        "",
        f"Система: {info['platform']}",
        f"Процессор: {info['cpu']}",
        f"Компилятор: {info['compiler']} ({info['source_language']})",
        f"Потоки: {', '.join(map(str, info['threads']))}. Прогрев: 1 запуск. Зачётных запусков: {info['repeats']}.",
        "",
        "Медиана внутренних таймеров программ. Ускорение S(p) = T(1) / T(p). Эффективность E(p) = S(p) / p.",
        "",
        "| Задача | Размер | Лучшее p | T(1), мс | T(p), мс | Ускорение | Эффективность |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        text.append(f"| {row['label']} | {number(row['size'])} | {row['threads']} | "
                    f"{row['time_1_ms']:.5g} | {row['time_p_ms']:.5g} | "
                    f"{row['speedup']:.4g} | {row['efficiency_pct']:.4g}% |")
    text.extend([
        "",
        "В этой таблице показан наибольший вход каждой серии. Для оболочки выбран квадрат, для опциона колл на одну акцию.",
        "",
        "- measurements.csv содержит все повторы, медианы, ускорения и эффективности.",
        "- accuracy.csv содержит эталоны и оценки ошибок. Для опциона estimate_1 соответствует MCG59, estimate_2 соответствует Соболю.",
        "- slide_values.csv и slide_speedup.csv дают числа для таблицы и графика на слайдах.",
        "- charts содержит SVG по времени, ускорению, эффективности и точности.",
        "- run_info.json хранит параметры входов, настройки замера и параметры системы.",
    ])
    (folder / "summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def main():
    args = arguments()
    compiler = shutil.which(args.cc)
    if compiler is None:
        raise FileNotFoundError(f"Компилятор {args.cc} недоступен. Укажите --cc.")
    source_dir = args.sources.resolve()
    source_sha256 = {}
    for program in PROGRAMS.values():
        source = source_dir / (program + ".c")
        if not source.is_file():
            raise FileNotFoundError(f"Не найден исходник {source}")
        source_sha256[source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    available = cpu_count()
    threads = args.threads or sorted({p for p in (1, 2, 4, 6, 12, min(12, available)) if p <= available})
    repeats = args.repeats or (2 if args.quick else 5)
    args.output.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc)
    folder = Path(tempfile.mkdtemp(prefix=timestamp.strftime("%Y%m%d-%H%M%SZ-"), dir=args.output.resolve()))
    version = checked([compiler, "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
    info = dict(platform=platform.platform(), cpu=cpu_name(), available_logical_cpus=available,
                compiler=version.splitlines()[0], source_language="C17", source_sha256=source_sha256,
                flags=FLAGS + LINK_FLAGS, threads=threads, repeats=repeats,
                warmups_per_configuration=1, quick=args.quick, utc_started=timestamp.isoformat(),
                accuracy_threads=threads[-1], accuracy_seed_pi=[42, 777], accuracy_seed_option=7777777,
                point_generator_seed=2026, square_coordinate_range=[-10**9, 10**9],
                inherited_openmp_settings={key: os.environ[key] for key in ("OMP_PROC_BIND", "OMP_PLACES",
                    "OMP_WAIT_POLICY", "GOMP_CPU_AFFINITY") if key in os.environ}, performance_cases=[])
    print(f"Каталог прогона: {folder}", flush=True)
    rows, accuracy = [], []
    with tempfile.TemporaryDirectory(prefix="build-", dir=folder) as scratch:
        work = Path(scratch)
        binaries = compile_programs(compiler, source_dir, work)
        for task in PROGRAMS:
            check_task(binaries, task, threads)
            for case in cases(task, args.quick, work):
                print(f"Замер {case.task}/{case.name}, размер {case.size}", flush=True)
                rows.extend(measure(binaries, case, threads, repeats))
                info["performance_cases"].append(dict(task=case.task, case=case.name, size=case.size,
                    args=case.args, generated_input=case.input_file.name if case.input_file else None))
            if task in ("pi", "option"):
                accuracy.extend(accuracy_runs(binaries, task, threads[-1], args.quick))
    write_csv(folder / "measurements.csv",
              KEYS + [f"time_{i}_s" for i in range(1, repeats+1)] + ["median_s", "speedup", "efficiency"], rows)
    write_csv(folder / "accuracy.csv",
              ["task", "samples", "reference", "estimate_1", "abs_error_1", "estimate_2", "abs_error_2",
               "estimated_std_error", "seed", "quadrature_change", "reference_panels"], accuracy)
    groups = result_groups(rows)
    summary(folder, info, slide_tables(folder, groups))
    charts(folder, groups, accuracy)
    (folder / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Готово. Таблицы и графики: {folder}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, KeyError, ValueError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        sys.exit(1)
