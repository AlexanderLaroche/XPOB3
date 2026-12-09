"""
Compile-only check of the CUDA kernels for several GPU architectures, without a GPU (NVRTC; optional
ptxas for the register / shared-memory use of each kernel).

    pip install "cuda-python<13" nvidia-cuda-nvrtc-cu12 [nvidia-cuda-nvcc-cu12]   # once
    python tests/check_kernels_build.py                  # sm_61 (production), sm_80 (A100), sm_90 (H100)
    python tests/check_kernels_build.py 61 75 86

Only device code is compiled: each source is cut at its first `extern "C"` host entry point (NVRTC has no
host compiler). The build that runs (xpob/kernels.py, nvcc) also compiles the host wrappers, so this is a
syntax / type / resource check, not a test of results (tests/test_kernels.py does that on a GPU).
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xpob import kernels                                         # noqa: E402

SOURCES = {name: getattr(kernels, name) for name in dir(kernels) if name.startswith("_SRC")}


def ptxas_path():
    try:
        import nvidia.cuda_nvcc
        p = Path(list(nvidia.cuda_nvcc.__path__)[0]) / "bin" / "ptxas"
        if p.exists():
            return str(p)
    except ImportError:
        pass
    nvcc = kernels._nvcc()                       # the CUDA toolkit the real build uses
    if nvcc and (Path(nvcc).parent / "ptxas").exists():
        return str(Path(nvcc).parent / "ptxas")
    return shutil.which("ptxas")


def check(name, src, arch, ptxas):
    from cuda.bindings import nvrtc
    dev = src                                                  # host launchers: #ifndef __CUDACC_RTC__
    dev = "#define INFINITY __int_as_float(0x7f800000)\n" + "\n".join(
        line for line in dev.splitlines() if not line.startswith("#include"))
    _, prog = nvrtc.nvrtcCreateProgram(dev.encode(), f"{name}.cu".encode(), 0, [], [])
    opts = [f"--gpu-architecture=compute_{arch}".encode()] + [f.encode() for f in kernels.NVCC_FLAGS
                                                              if f.startswith("-fmad")]
    res = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]
    _, n = nvrtc.nvrtcGetProgramLogSize(prog)
    log = b" " * n
    nvrtc.nvrtcGetProgramLog(prog, log)
    log = "\n".join(l for l in log.decode().strip("\0 \n").splitlines() if "deprecated" not in l).strip()
    if res != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        print(f"{name} sm_{arch}: FAILED\n{log}")
        return False
    info = ""
    if ptxas:
        _, n = nvrtc.nvrtcGetPTXSize(prog)
        ptx = b" " * n
        nvrtc.nvrtcGetPTX(prog, ptx)
        with tempfile.NamedTemporaryFile(suffix=".ptx", delete=False) as f:
            f.write(ptx.rstrip(b"\0"))
        out = subprocess.run([ptxas, f"-arch=sm_{arch}", "-v", f.name, "-o", os.devnull],
                             capture_output=True, text=True)
        os.unlink(f.name)
        if out.returncode:
            print(f"{name} sm_{arch}: ptxas FAILED\n{out.stderr}")
            return False
        fn = None
        for line in out.stderr.splitlines():
            if "entry function" in line:
                fn = line.split("'")[1]
                m = re.match(r"_Z(\d+)", fn)                         # demangle the name only
                fn = fn[m.end():m.end() + int(m.group(1))] if m else fn
            elif fn and re.search(r"[1-9]\d* bytes spill stores", line):
                info += f"\n  {fn}: {line.strip()}"
            elif "Used" in line and fn:
                info += f"\n  {fn}: {line.split('info    : ')[-1].strip()}"
    print(f"{name} sm_{arch}: ok{info}" + (f"\n  {log}" if log else ""))
    return True


def main():
    archs = sys.argv[1:] or ["61", "80", "90"]
    ptxas = ptxas_path()
    ok = all(check(name, src, a, ptxas) for name, src in SOURCES.items() for a in archs)
    print("PASS kernels compile" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
