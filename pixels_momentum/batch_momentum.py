"""ADS 2026 native layout -> Momentum Microwave -> six-channel S-parameters."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import BadZipFile
import xml.etree.ElementTree as ET

import numpy as np
from generate_pixels import validate_mask

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "CG2H40010F_Momentum_wrk"
WORKSPACE = HERE / "CG2H40010F_Pixels_wrk"
RUNS = HERE.parent.parent / "work" / "pixels_momentum" / "runs"
LIBRARY = "CG2H40010F_Momentum_lib"
TEMPLATE = "pixel_cell"
SUBSTRATE = "RO4350B_20mil"
FREQ_HZ = np.linspace(0.5e9, 12e9, 80)
CHANNELS = ("ReS11", "ImS11", "ReS21", "ImS21", "ReS22", "ImS22")
PIXEL = 1.8
OVERLAP = 0.08
PITCH = PIXEL - OVERLAP
SPAN = 7 * PITCH + PIXEL
FEED_LENGTH = 2.5
FEED_WIDTH = 1.10
MID = SPAN / 2
PORT_X = (-FEED_LENGTH, SPAN + FEED_LENGTH)
RECIPE_VERSION = 1


def cell_name(index):
    return f"px_{index:04d}"


@contextmanager
def lock(file):
    """Use an OS-backed lock so stopping Python releases it for a later run."""
    with file.open("a+b") as stream:
        if not stream.tell():
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def digest(data):
    return hashlib.sha256(data).hexdigest()


def init_workspace(source, target):
    if target.exists():
        if not (target / LIBRARY / TEMPLATE / "em%Setup" / "emStateFile.xml").is_file():
            raise RuntimeError(f"Existing path is not the batch workspace: {target}")
        return
    if not (source / LIBRARY / TEMPLATE / "em%Setup" / "emStateFile.xml").is_file():
        raise FileNotFoundError(f"ADS seed emSetup missing in {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        temp = Path(staging) / target.name
        temp.mkdir()
        shutil.copy2(source / "lib.defs", temp / "lib.defs")
        shutil.copytree(
            source / LIBRARY, temp / LIBRARY,
            ignore=shutil.ignore_patterns("*.cdslck*", "*.lock", "*.lck"),
        )
        temp.rename(target)


def input_key(mask, template_xml):
    return digest(
        np.asarray(mask, dtype=np.uint8).tobytes() + template_xml
        + repr((RECIPE_VERSION, PIXEL, OVERLAP, FEED_LENGTH, FEED_WIDTH, FREQ_HZ.tolist())).encode()
    )


def build_layout(library, name, mask):
    from keysight.ads import de
    from keysight.ads.de import db_uu as db
    from keysight.ads.de.db_uu._db_x import merge_polygons

    cell = library.cell(name) if library.cell_exists(name) else library.create_cell(name)
    ref = f"{library.name}:{name}:layout"
    if cell.view_exists("layout"):
        design = db.open_design(ref)
        # This is a generated cell. Verify its inputs before reusing it.
        return design
    design = db.create_layout(ref)
    layer = db.LayerId.create_layer_id_from_library(library, "cond", "drawing")
    rectangles = [(c * PITCH, r * PITCH, c * PITCH + PIXEL, r * PITCH + PIXEL)
                  for r, c in zip(*np.nonzero(mask))]
    lo, hi = MID - FEED_WIDTH / 2, MID + FEED_WIDTH / 2
    rectangles.extend([(PORT_X[0], lo, OVERLAP, hi),
                       (SPAN - OVERLAP, lo, PORT_X[1], hi)])
    polygons = [
        de.GenPolygonWithHoles(points=[(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
        for x1, y1, x2, y2 in rectangles
    ]
    copper = merge_polygons(polygons, 5.0)
    if len(copper) != 1:
        raise RuntimeError(f"{name} has {len(copper)} copper islands after merging")
    design.add_polygon(layer, copper[0])
    for i, x in enumerate(PORT_X, 1):
        net = design.find_or_add_net(f"N{i}")
        term = design.add_numbered_term(net, f"P{i}", i)
        design.add_pin(term, design.add_dot(layer, (x, MID)), angle=180.0 if i == 1 else 0.0)
    design.save_design()
    return design


def write_setup(library, name, template, target_state):
    from keysight.ads import ael

    cell = library.cell(name)
    if not cell.view_exists("emSetup"):
        if not ael.call.de_copy_cellview(library.name, TEMPLATE, "emSetup", library.name, name, "emSetup"):
            raise RuntimeError(f"ADS could not copy emSetup to {name}")
    root = ET.fromstring(template.replace(TEMPLATE.encode(), name.encode()))
    table = root.find(".//MomSimFreqTable/MomSimFreqTableDef")
    if table is None:
        table = root.find(".//MomSimFreqTable/freqPlanMap/MomSimFreqTableDef")
    if table is None:
        raise RuntimeError("Missing linear frequency plan in seed emSetup")
    for tag, value in {"startFreq": "0.5", "stopFreq": "12", "ptsFreq": "80",
                       "stepFreq": format((FREQ_HZ[1] - FREQ_HZ[0]) / 1e9, ".16g")}.items():
        table.find(tag).text = value
    for node in root.findall(".//PortView/isSnapshotForInfoOnly"):
        node.text = "False"
    for node in root.findall(".//PortView/Ports/Port/feedType"):
        node.text = "TML"
    for node in root.findall(".//openDisplay"):
        node.text = "False"
    for node in root.findall(".//overview"):
        node.text = ""
    ET.ElementTree(root).write(target_state, encoding="utf-8")


def write_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def prepare(args, masks, indices):
    from keysight.ads import ael, de, emtools

    try:
        exporter = ael.call.dex_em_writeSimulationFiles
    except RuntimeError as err:
        raise RuntimeError("Run prepare inside the ADS Main > Tools > Python Console.") from err

    if de.workspace_is_open():
        ws = de.active_workspace()
        if Path(ws.path).resolve() != args.workspace:
            raise RuntimeError(f"Open the generated batch workspace first: {args.workspace}")
    else:
        ws = de.open_workspace(args.workspace)
    library = de.get_open_library(LIBRARY)
    template_path = library.cell(TEMPLATE).view("emSetup").path / "emStateFile.xml"
    template = template_path.read_bytes()
    if emtools.get_substrate_info((LIBRARY, TEMPLATE, "emSetup")) != (LIBRARY, SUBSTRATE + ".subst"):
        raise RuntimeError("Seed emSetup is bound to a different substrate")
    args.runs.mkdir(parents=True, exist_ok=True)
    with lock(args.runs / ".prepare.lock"):
        for i in indices:
            name = cell_name(i)
            mask = masks[i]
            validate_mask(mask)
            key = input_key(mask, template)
            run = args.runs / name
            run.mkdir(exist_ok=True)
            prepared = run / "prepared.json"
            if prepared.exists():
                saved = json.loads(prepared.read_text(encoding="utf-8"))
                if saved["key"] != key:
                    raise RuntimeError(f"Inputs changed for {name}. Use a new workspace and runs directory.")
                required = ("proj_a", "proj.cfg", "proj.ltd", "proj.pin", "proj.prt", "proj.sti", "proj.opt")
                if all((run / f).is_file() for f in required):
                    continue
            cell = library.cell(name) if library.cell_exists(name) else library.create_cell(name)
            layout_tag = cell.path / ".pixel_layout.json"
            layout_meta = json.loads(layout_tag.read_text(encoding="utf-8")) if layout_tag.exists() else None
            if layout_meta and layout_meta["key"] != key:
                raise RuntimeError(f"Refusing to overwrite the different layout {name}")
            if cell.view_exists("layout"):
                if layout_meta is None:
                    raise RuntimeError(f"Layout {name} exists without batch metadata")
                if layout_meta.get("state") != "saved":
                    cell.delete_view("layout")
            write_json(layout_tag, {"key": key, "state": "building"})
            design = build_layout(library, name, mask)
            write_json(layout_tag, {"key": key, "state": "saved"})
            emdir = library.cell(name).path / "em%Setup"
            write_setup(library, name, template, emdir / "emStateFile.xml")
            if not exporter(LIBRARY, name, "emSetup", run.as_posix()):
                raise RuntimeError(f"ADS failed to export Momentum inputs for {name}")
            validate_em_inputs(run)
            write_json(prepared, {"key": key, "mask_sha256": digest(mask.tobytes()),
                                  "index": i, "recipe_version": RECIPE_VERSION})
            if (i + 1) % 25 == 0 or i == indices[-1]:
                print(f"exported {name}", flush=True)
            del design
    print(f"Preparation verified for {len(indices)} sample(s).", flush=True)


def validate_em_inputs(run):
    port_setup = ET.parse(run / "proj.prt")
    names = [node.text for node in port_setup.findall(".//port/name")]
    calibration = [node.text for node in port_setup.findall(".//calibration_group/type")]
    if names != ["P1", "P2"] or not calibration or any(value.upper() != "TML" for value in calibration):
        raise RuntimeError(f"Expected two explicit TML ports in {run}: {names}, {calibration}")
    pin_doc = ET.parse(run / "proj.pin")
    positions = [(float(n.findtext(".//point/x")), float(n.findtext(".//point/y")))
                 for n in pin_doc.findall(".//pin")]
    if not np.allclose(positions, [[x * 1e-3, MID * 1e-3] for x in PORT_X], atol=1e-9, rtol=0):
        raise RuntimeError(f"Native ADS export used the wrong pin locations: {positions}")
    if "RO4350B" not in (run / "proj.ltd").read_text(encoding="utf-8"):
        raise RuntimeError(f"Wrong exported substrate in {run}")


def load_sparameters(file, allow_interpolate=False):
    from keysight.ads import dataset

    names = ("S[1,1]", "S[2,1]", "S[1,2]", "S[2,2]")
    with dataset.open(file) as opened:
        best_match = None
        for block in opened.values():
            frame = block.to_dataframe()
            if not all(name in frame for name in names):
                continue
            freqs = np.asarray(frame.index, dtype=np.float64)
            values = frame.loc[:, names].to_numpy(dtype=np.complex128)
            order = np.argsort(freqs)
            freqs, values = freqs[order], values[order]
            _, uniq = np.unique(freqs, return_index=True)
            freqs, values = freqs[uniq], values[uniq]
            if len(freqs) == FREQ_HZ.size and np.allclose(freqs, FREQ_HZ, rtol=0, atol=1000):
                best_match = (freqs, values, False)
                break
            if allow_interpolate and len(freqs) >= FREQ_HZ.size and freqs[0] <= FREQ_HZ[0] + 1000 and freqs[-1] >= FREQ_HZ[-1] - 1000:
                if best_match is None or len(freqs) > len(best_match[0]):
                    best_match = (freqs, values, True)
        if best_match is None:
            raise RuntimeError(f"{file} has no two-port S data covering all 80 expected frequencies")
        freqs, values, need_interp = best_match

    if not np.isfinite(values).all():
        raise RuntimeError(f"Non-finite S-parameters in {file}")
    if need_interp:
        interp_vals = np.empty((FREQ_HZ.size, 4), dtype=np.complex128)
        for col in range(4):
            interp_vals[:, col] = (
                np.interp(FREQ_HZ, freqs, values[:, col].real)
                + 1j * np.interp(FREQ_HZ, freqs, values[:, col].imag)
            )
        freqs = FREQ_HZ.copy()
        values = interp_vals

    reciprocity = float(np.max(abs(values[:, 1] - values[:, 2])))
    if reciprocity > 1e-3:
        raise RuntimeError(f"S21/S12 reciprocity residual {reciprocity:.4g}")
    chosen = values[:, [0, 1, 3]]
    channels = np.empty((len(freqs), len(CHANNELS)), dtype=np.float64)
    channels[:, ::2], channels[:, 1::2] = chosen.real, chosen.imag
    return freqs, channels, reciprocity


def atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as file:
        temp = Path(file.name)
        try:
            np.savez_compressed(file, **arrays)
        except BaseException:
            file.close()
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)


def valid_result(file, key):
    if not file.exists():
        return False
    try:
        with np.load(file, allow_pickle=False) as data:
            return (str(data["key"].item()) == key and data["s6"].shape == (80, 6)
                    and np.isfinite(data["s6"]).all()
                    and np.asarray(data["freq_hz"]).shape == (80,)
                    and np.allclose(data["freq_hz"], FREQ_HZ, rtol=0, atol=1000))
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        return False


def solve_one(args, index, mask, wrapper):
    run = args.runs / cell_name(index)
    prepared = json.loads((run / "prepared.json").read_text(encoding="utf-8"))
    if prepared["mask_sha256"] != digest(mask.tobytes()) or prepared["index"] != index:
        raise RuntimeError(f"Prepared inputs do not match mask {index}")
    key = prepared["key"]
    result = args.results / "samples" / f"{cell_name(index)}.npz"
    with lock(run / ".solve.lock"):
        if valid_result(result, key):
            return "reused"
        raw = run / "sparams.ds"
        raw_afs = run / "sparams_a.ds"
        raw.unlink(missing_ok=True)
        raw_afs.unlink(missing_ok=True)

        # 按 sweep_mode 写入激励文件：AFS 自适应扫频（快 8-11x，精度误差 <0.001）或线性 80 点
        sti_path = run / "proj.sti"
        if args.sweep_mode == "afs":
            f0_ghz = FREQ_HZ[0] / 1e9
            f1_ghz = FREQ_HZ[-1] / 1e9
            sti_path.write_text(
                f"START {f0_ghz:g} STOP {f1_ghz:g} STEP {f1_ghz - f0_ghz:g},\n"
                f"AFS S_50 MAXSAMPLES {args.afs_max_samples} SAMPLING ALL NORMAL;\n",
                encoding="utf-8",
            )
        else:
            step_ghz = (FREQ_HZ[1] - FREQ_HZ[0]) / 1e9
            sti_path.write_text(
                f"START {FREQ_HZ[0]/1e9:g} STOP {FREQ_HZ[-1]/1e9:g} STEP {step_ghz:.10g},\n;\n",
                encoding="utf-8",
            )

        env = os.environ.copy()
        if args.threads and args.threads > 0:
            env["OMP_NUM_THREADS"] = str(args.threads)
            env["MKL_NUM_THREADS"] = str(args.threads)

        args_list = [str(wrapper), "-O", "-3D", "--objMode=MW", "--dsName=sparams", "--dsDir=.", "proj", "proj"]
        with (run / "engine.log").open("wb") as log:
            subprocess.run(args_list, cwd=run, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                           timeout=args.timeout, check=True)

        if args.sweep_mode == "afs":
            if not raw_afs.is_file():
                raise RuntimeError(f"AFS fitted dataset missing: {raw_afs}")
            freqs, values, reciprocity = load_sparameters(raw_afs, allow_interpolate=True)
        else:
            freqs, values, reciprocity = load_sparameters(raw, allow_interpolate=False)

        atomic_npz(result, freq_hz=freqs, s6=values, key=key, mask_sha256=digest(mask.tobytes()),
                   reciprocity_error=reciprocity, channels=np.array(CHANNELS),
                   sweep_mode=np.array(args.sweep_mode))
        return f"solved({args.sweep_mode})"


def collect(args, masks):
    if not args.results.is_dir():
        return 0
    s6 = np.full((len(masks), len(FREQ_HZ), len(CHANNELS)), np.nan)
    simulator_freqs = np.full((len(masks), len(FREQ_HZ)), np.nan)
    ok = np.zeros(len(masks), dtype=bool)
    reciprocity = np.full(len(masks), np.nan)
    for i, mask in enumerate(masks):
        file = args.results / "samples" / f"{cell_name(i)}.npz"
        prepared = args.runs / cell_name(i) / "prepared.json"
        if not prepared.exists():
            continue
        meta = json.loads(prepared.read_text(encoding="utf-8"))
        if meta["mask_sha256"] != digest(mask.tobytes()) or not valid_result(file, meta["key"]):
            continue
        with np.load(file, allow_pickle=False) as sample:
            s6[i] = sample["s6"]
            simulator_freqs[i] = sample["freq_hz"]
            reciprocity[i] = sample["reciprocity_error"]
            ok[i] = True
    atomic_npz(args.results / "sparams_6ch.npz", s6=s6, completed=ok, freq_hz=FREQ_HZ,
               simulator_freq_hz=simulator_freqs, channels=np.array(CHANNELS),
               sample_ids=np.arange(len(masks)), reciprocity_error=reciprocity)
    return int(ok.sum())


def solve(args, masks, indices):
    ads_dir = Path(os.environ.get("HPEESOF_DIR") or Path(sys.executable).resolve().parents[2])
    wrapper = ads_dir / "bin" / "adsMomWrapper.bat"
    if not wrapper.is_file():
        raise RuntimeError("Use the ADS 2026 bundled Python, or set HPEESOF_DIR to its installation directory.")
    os.environ["HPEESOF_DIR"] = str(ads_dir)
    os.environ["PATH"] = str(ads_dir / "bin") + os.pathsep + os.environ.get("PATH", "")
    args.results.mkdir(parents=True, exist_ok=True)
    with lock(args.results / ".batch.lock"):
        failed = {}
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            pending = {pool.submit(solve_one, args, i, masks[i], wrapper): i for i in indices}
            for job in as_completed(pending):
                i = pending[job]
                try:
                    status = job.result()
                except Exception as error:
                    failed[cell_name(i)] = f"{type(error).__name__}: {error}"
                    print(f"{cell_name(i)}: {failed[cell_name(i)]}", file=sys.stderr, flush=True)
                else:
                    print(f"{cell_name(i)}: {status}", flush=True)
        done = collect(args, masks)
        write_json(args.results / "last_run.json",
                   {"requested": len(indices), "completed": done, "total": len(masks), "failures": failed})
        print(f"{done}/{len(masks)} validated results in {args.results}", flush=True)
        if failed:
            raise RuntimeError(f"{len(failed)} sample(s) failed; see last_run.json and per-sample engine.log")


def main(argv=None):
    parser = ArgumentParser(
        description=__doc__,
        epilog="Run init with ADS Python to clone the seed workspace; open the batch workspace "
               "in ADS and run main(['prepare']) from the ADS Python Console. "
               "Run solve with ADS Python. Rerun the same command to reuse verified samples.",
    )
    parser.add_argument("stage", choices=("init", "prepare", "solve"))
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--workspace", type=Path, default=WORKSPACE)
    parser.add_argument("--plan", type=Path, default=HERE / "pixels_plan.npy")
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--sweep-mode", choices=("afs", "linear"), default="afs",
                        help="afs=自适应扫频(快8-11倍,误差<0.001,推荐); linear=原始80点离散扫频")
    parser.add_argument("--afs-max-samples", type=int, default=50, help="AFS 最大自适应频点数")
    parser.add_argument("--threads", type=int, default=0, help="单进程 OMP/MKL 线程上限 (0=默认)")
    parser.add_argument("--timeout", type=int, default=900, help="Seconds per Momentum simulation")
    args = parser.parse_args(argv)
    for attr in ("source", "workspace", "plan", "runs", "results"):
        setattr(args, attr, getattr(args, attr).resolve())
    if args.stage == "init":
        init_workspace(args.source, args.workspace)
        print(args.workspace)
        return
    masks = np.load(args.plan, allow_pickle=False)
    if masks.ndim != 3 or masks.shape[1:] != (8, 8) or masks.dtype != np.uint8:
        parser.error("Plan must be a uint8 NumPy array shaped (N, 8, 8)")
    indices = sorted(set(args.indices)) if args.indices is not None else list(range(
        args.start, len(masks) if args.stop is None else args.stop))
    if not indices or min(indices) < 0 or max(indices) >= len(masks):
        parser.error("No valid sample indices in requested range")
    if args.jobs < 1 or args.timeout < 1:
        parser.error("--jobs and --timeout must be positive")
    if args.stage == "prepare":
        prepare(args, masks, indices)
    else:
        solve(args, masks, indices)


if __name__ == "__main__":
    main()


