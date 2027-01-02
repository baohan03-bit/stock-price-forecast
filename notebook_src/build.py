"""Dựng lại notebook 01, 03, 04 từ mã nguồn, chạy và xuất HTML.

  .venv\\Scripts\\python.exe notebook_src\\build.py          mọi notebook
  .venv\\Scripts\\python.exe notebook_src\\build.py 03       chỉ notebook 03

Nội dung notebook nằm trong make_nb01.py, make_nb03.py, make_nb04.py; phần kết luận
nằm trong ket_luan_03.md, ket_luan_04.md (sửa số liệu ở đó khi dữ liệu thay đổi).
Notebook được chạy bằng chính Python đang gọi script này (nên dùng .venv).
"""
import subprocess
import sys
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter
from nbconvert.preprocessors import ExecutePreprocessor

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
NOTEBOOKS = {
    "01": ("make_nb01.py", "01_du_lieu_eda.ipynb", []),
    "03": ("make_nb03.py", "03_so_sanh_mo_hinh.ipynb", [str(SRC / "ket_luan_03.md")]),
    "04": ("make_nb04.py", "04_xu_huong_rui_ro.ipynb", [str(SRC / "ket_luan_04.md")]),
}


def kernel_name():
    """Kernel trỏ tới Python hiện tại; tạo nếu chưa có (cài trong .venv)."""
    from jupyter_client.kernelspec import KernelSpecManager
    name = "vnindex"
    if name not in KernelSpecManager().find_kernel_specs():
        subprocess.run([sys.executable, "-m", "ipykernel", "install", "--sys-prefix",
                        "--name", name, "--display-name", "Python (.venv vnindex)"], check=True)
    return name


def build(key):
    script, out, extra = NOTEBOOKS[key]
    path = ROOT / out
    subprocess.run([sys.executable, str(SRC / script), str(path), *extra], check=True)
    nb = nbformat.read(path, as_version=4)
    ExecutePreprocessor(timeout=1800, kernel_name=kernel_name()).preprocess(
        nb, {"metadata": {"path": str(ROOT)}})
    nbformat.write(nb, path)
    html, _ = HTMLExporter().from_notebook_node(nb)
    path.with_suffix(".html").write_text(html, encoding="utf-8")
    print(f"Đã dựng {out} và {path.with_suffix('.html').name}", flush=True)


if __name__ == "__main__":
    for k in sys.argv[1:] or list(NOTEBOOKS):
        build(k)
