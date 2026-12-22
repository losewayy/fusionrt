"""Build and exercise the sibling projects on one configured release GPU runner."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from uuid import UUID

import torch


def required_path(name):
    value = os.environ.get(name)
    path = Path(value).resolve() if value else None
    if path is None or not path.exists():
        raise ValueError(f"Set {name} to an existing path")
    return path


def run(*command, cwd=None, env=None, capture=False):
    command = list(map(str, command))
    print(subprocess.list2cmdline(command), flush=True)
    return subprocess.run(command, cwd=cwd, env=env, check=True, text=True, encoding="utf-8", errors="replace",
                          stdout=subprocess.PIPE if capture else None).stdout


def compiler_build(src, build, arch, *flags):
    run("cmake", "-S", src, "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_CUDA_ARCHITECTURES={arch}-real", *flags)
    run("cmake", "--build", build)
    run("ctest", "--test-dir", build, "--output-on-failure", "--no-tests=error")


def cuda_uuid(value):
    if isinstance(value, str):
        try:
            return UUID(value.lower().removeprefix("gpu-")).hex
        except ValueError:
            return None
    return None


def profile_number_matches(applied, expected):
    # Older engines wrote rounded numbers with nine significant digits.
    return (type(applied) in (float, int) and type(expected) in (float, int)
            and math.isfinite(applied) and math.isfinite(expected)
            and math.isclose(applied, expected, rel_tol=5e-9))


def check_layered_trace_ids(reference, observed):
    def ids(output):
        match = re.search(r"^output_ids:((?: -?\d+)+)$", output, flags=re.MULTILINE)
        if not match:
            raise RuntimeError("Missing token IDs in layered trace replay")
        return match[1].split()

    if ids(reference) != ids(observed):
        raise RuntimeError("Layered decode tracing changed token IDs during seeded eager replay")


def check_engine(engine, baseline, model, profile, report_dir):
    common = ["run", "--backend", "cuda", "--model", model, "--profile", profile, "--no-mmproj",
              "--prompt", "Explain why pinned memory helps asynchronous copies in one sentence.",
              "--steps", "48", "--max-seq", "1024", "--ignore-eos"]
    args = common + ["--temp", "0", "--warmup", "4"]
    decode = {"baseline": [], "candidate": []}
    ids = set()
    for repeat in range(3):
        order = [("baseline", baseline), ("candidate", engine)]
        for name, exe in (order if repeat % 2 == 0 else reversed(order)):
            output = run(exe, *args, capture=True)
            (report_dir / f"engine-{name}-{repeat}.log").write_text(output, encoding="utf-8")
            tokens = re.search(r"^output_ids:((?: -?\d+)+)$", output, flags=re.MULTILINE)
            prompt = re.search(r"\bprompt_toks=(\d+)", output)
            generated = re.search(r"\bgen_toks=(\d+)", output)
            rate = re.search(r"\bdecode_tok/s=([0-9.eE+-]+)", output)
            if (not tokens or not prompt or not generated or int(generated[1]) != 48
                    or len(tokens[1].split()) != int(prompt[1]) + 48 or not rate or float(rate[1]) <= 0):
                raise RuntimeError(f"{name} did not produce a complete timed decode")
            ids.add(tokens[1])
            decode[name].append(float(rate[1]))
    ratio = statistics.median(decode["candidate"]) / statistics.median(decode["baseline"])
    (report_dir / "engine-gate.json").write_text(
        json.dumps({"decode_tokens_per_second": decode, "token_ids_match": len(ids) == 1, "median_ratio": ratio},
                   indent=2) + "\n", encoding="utf-8",
    )
    if len(ids) != 1 or ratio < 0.90:
        raise RuntimeError(f"Model token parity or decode throughput failed, candidate/baseline ratio {ratio:.3f}")
    trace = report_dir / "engine-ops.json"
    # Use the same eager path on both sides. Sampling exposes changes to
    # prompt state which need not move the top logit.
    replay = common + ["--no-graph", "--seed", "259", "--temp", "1", "--top-p", "0.95", "--top-k", "20"]
    observed = run(engine, *replay, "--profile-ops", trace, capture=True)
    result = json.loads(trace.read_text(encoding="utf-8"))
    if any(op.get("execution") == "layered_decode_stage" for op in result["ops"]):
        check_layered_trace_ids(run(engine, *replay, capture=True), observed)
    applied = result.get("applied_device_profile", {})
    expected = json.loads(profile.read_text(encoding="utf-8-sig"))
    uuid = cuda_uuid(expected.get("device_uuid"))
    measurements = expected.get("mmq_measurements", [])
    if (applied.get("loaded_from_file") is not True or applied.get("backend") != "cuda" or not uuid
            or uuid != cuda_uuid(applied.get("device_uuid")) or uuid != cuda_uuid(result.get("device_uuid"))
            or (measurements and applied.get("mmq_measurement_count") != len(measurements))
            or (expected.get("generated_at") is not None and applied.get("generated_at") != expected["generated_at"])
            or any(not profile_number_matches(applied.get(key), expected[key])
                   for key in ("measured_hbm_bw_gbps", "pcie_h2d_gbps", "cpu_q4_gemv_gbps")
                   if expected.get(key) is not None)):
        raise RuntimeError("The timed engine did not confirm the requested device profile")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("wddm", "portable"))
    parser.add_argument("--engine-build-dir", type=Path, help="Reconfigure, rebuild and test the engine in this directory")
    args = parser.parse_args()
    windows = args.mode == "wddm"
    if windows != (os.name == "nt") or not torch.cuda.is_available():
        raise RuntimeError("This runner must expose a CUDA GPU on the requested operating system")
    major, minor = torch.cuda.get_device_capability(0)
    arch = major * 10 + minor
    allow_env = os.environ.get("FUSIONRT_ALLOW_ARCH", "").strip()
    if allow_env:
        allowed = {int(tok.strip()) for tok in allow_env.split(",") if tok.strip()}
        if arch not in allowed:
            raise RuntimeError(f"Unexpected CUDA capability sm_{arch} (FUSIONRT_ALLOW_ARCH={allow_env})")
    elif arch < 80:
        raise RuntimeError(f"CUDA capability sm_{arch} is below minimum supported sm_80")
    device_uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
    if not device_uuid or torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        raise RuntimeError("The release runtime must expose the CUDA UUID and CUPTI activities")
    if windows:
        uuid = str(device_uuid)
        gpu_id = uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
        driver_model = run("nvidia-smi", "--id", gpu_id, "--query-gpu=driver_model.current",
                           "--format=csv,noheader", capture=True).strip()
        if driver_model != "WDDM":
            raise RuntimeError("The Windows release runner must use WDDM on the selected GPU")

    root = Path(__file__).resolve().parents[1]
    bridge, inferpeak, kernprobe = (root.parent / name for name in ("ComfyUI-FusionRT", "inferpeak", "kernprobe"))
    host = required_path("COMFYUI_DIR")
    expected_host = os.environ.get("COMFYUI_RELEASE_REF")
    if not expected_host:
        raise ValueError("Set COMFYUI_RELEASE_REF to the reference ComfyUI commit")
    host_git = ("git", "-c", f"safe.directory={host.as_posix()}", "-C", host, "rev-parse")
    if run(*host_git, "HEAD", capture=True).strip() != run(*host_git, f"{expected_host}^{{commit}}", capture=True).strip():
        raise RuntimeError("The host checkout differs from COMFYUI_RELEASE_REF")
    baseline = required_path("FUSIONRT_BASELINE_BIN")
    model = required_path("FUSIONRT_RELEASE_LLM")
    qwen = [required_path(f"FUSIONRT_RELEASE_QWEN_{name}") for name in ("GGUF", "TEXT_ENCODER", "VAE")] if windows else None
    out = root / "build" / "gpu-release" / args.mode
    out.mkdir(parents=True, exist_ok=True)
    exe_suffix = ".exe" if windows else ""
    shim_name = "fusionrt_attention_bench.dll" if windows else "libfusionrt_attention_bench.so"
    build = args.engine_build_dir.resolve() if args.engine_build_dir else out / "fusionrt"
    compiler_build(root, build, arch, "-DFUSIONRT_ENABLE_CUDA=ON", "-DFUSIONRT_BUILD_ATTENTION_BENCH=ON",
                   f"-DFUSIONRT_ENABLE_VULKAN={'ON' if windows else 'OFF'}")
    compiler_build(inferpeak, out / "inferpeak", arch, "-DINFERPEAK_ENABLE_CUDA=ON", "-DINFERPEAK_ENABLE_VULKAN=OFF",
                   f"-DPython3_EXECUTABLE={sys.executable}")
    env = {**os.environ, "FUSIONRT_DIR": str(root), "FUSIONRT_CUDA_ARCHITECTURES": f"{arch}-real",
           "PYTHONPATH": os.pathsep.join(map(str, (bridge, host)))}
    run(sys.executable, "setup.py", "build_ext", "--inplace", cwd=bridge, env=env)
    run(sys.executable, "-c", "import torch; from fusionrt_comfy import ops_bridge as b; "
        "assert b.is_available(), b.load_error(); print(b.fusionrt_build_manifest())", cwd=bridge, env=env)
    cli = (sys.executable, "-m", "kernprobe", "verify-ops")
    formats = [arg for fmt in ("Q4_K", "Q4_KA", "Q5_KA", "Q6_K") for arg in ("--format", fmt)]
    run(*cli, "linear", "--device", "cuda:0", *([] if windows else formats),
        "--out", out / "linear.json", cwd=kernprobe, env=env)
    run(*cli, "attention", "--device", "cuda:0", "--library", build / shim_name,
        "--out", out / "attention.json", cwd=kernprobe, env=env)
    run(*cli, "attention", "--device", "cuda:0", "--library", build / shim_name,
        "--seq-len", "73", "--kv-len", "513", "--layout", "blhd", "--batch", "2",
        "--out", out / "attention-cross.json", cwd=kernprobe, env=env)
    run(sys.executable, "-m", "unittest", "test_dit.CudaTests.test_fusionrt_native_scopes",
        cwd=inferpeak / "tests", env={**env, "INFERPEAK_TEST_FUSIONRT_BRIDGE": "1",
                                      "PYTHONPATH": os.pathsep.join((str(inferpeak), env["PYTHONPATH"]))})
    profile = out / "device_profile.cuda.json"
    mmq = out / "mmq.json"
    run(build / ("fusionrt" + exe_suffix), "bench", "--suite", "mmq", "--output", mmq)
    run(out / "inferpeak" / ("inferpeak" + exe_suffix), "--backend", "cuda", "--device", "0",
        "--calibrate", "--mmq-measurements", mmq, "--profile-dir", out, "--json", out / "inferpeak.json")
    run(sys.executable, "-m", "kernprobe", "validate", out / "inferpeak.json", cwd=kernprobe, env=env)
    check_engine(build / ("fusionrt" + exe_suffix), baseline, model, profile, out)
    run(sys.executable, "-m", "kernprobe", "roofline", "--profile", profile, "--trace", out / "engine-ops.json",
        "--backend", "cuda", "--out", out / "engine-roofline.json", cwd=kernprobe, env=env)
    if qwen:
        qwen_args = (sys.executable, bridge / "tests" / "e2e_qwen_image21.py", "--comfyui-dir", host,
                     "--fusionrt-plugin-dir", bridge, "--gguf", qwen[0], "--text-encoder", qwen[1], "--vae", qwen[2])
        limits = [arg for flag, setting, default in (
            ("--max-load-to-sample-ratio", "LOAD_TO_SAMPLE_RATIO", "1.20"),
            ("--max-sampling-ratio", "SAMPLING_RATIO", "1.10"),
            ("--max-warm-step-ratio", "WARM_STEP_RATIO", "1.10"),
            ("--max-wddm-budget-ratio", "WDDM_BUDGET_RATIO", "1.00"),
        ) for arg in (flag, os.environ.get(f"FUSIONRT_RELEASE_QWEN_{setting}", default))]
        with tempfile.TemporaryDirectory(prefix="fusionrt-qwen-", dir=os.environ.get("RUNNER_TEMP")) as tmp:
            failed = []
            for name, options in (
                ("qwen", ("--attention-mode", "auto", "--repeats", "3", "--reserve-vram", "1.5", *limits)),
                ("qwen-dynamic", ("--vram-mode", "dynamic", "--resolution", "256", "--steps", "2")),
            ):
                destination = Path(tmp) / name
                try:
                    run(*qwen_args, "--out-dir", destination, *options, cwd=bridge, env=env)
                except subprocess.CalledProcessError:
                    failed.append(name)
                finally:
                    timing = destination / "timings.json"
                    if timing.is_file():
                        (out / name).mkdir(exist_ok=True)
                        shutil.copyfile(timing, out / name / timing.name)
            if failed:
                raise RuntimeError(f"Qwen validation failed for {', '.join(failed)}")


if __name__ == "__main__":
    main()
