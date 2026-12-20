# -*- coding: utf-8 -*-
"""用 matplotlib mathtext 渲染公式为 PNG（兼容 mathtext 子集）。"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs_formula")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["mathtext.fontset"] = "cm"
INK = "#16283c"


def render(tex, name, fs=22, pad=0.14):
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=fs, color=INK)
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=300, transparent=True, bbox_inches="tight", pad_inches=pad)
    plt.close(fig)
    return path


FORMULAS = {
    "f1_phr.png":
        r"$\mathrm{PHR}=\frac{N_{\mathrm{nonExistent}}}{N_{\mathrm{total}}}$",
    "f2_wilson.png":
        r"$\mathrm{CI}_{95}=\frac{\hat{p}+\frac{z^{2}}{2n}\pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{n}"
        r"+\frac{z^{2}}{4n^{2}}}}{1+\frac{z^{2}}{n}}\quad (z=1.96)$",
    "f3_eh_psd.png":
        r"$e^{H}=\exp\left(-\sum_{i}p_{i}\ln p_{i}\right)\quad\mathrm{PSD}=\frac{e^{H}}{N_{\mathrm{tasks}}}$",
    "f4_hs_novelty.png":
        r"$\mathrm{HS}=\alpha\frac{N_{\mathrm{non}}}{N_{\mathrm{all}}}+\beta\frac{N_{\mathrm{other}}}"
        r"{N_{\mathrm{all}}}\quad\mathrm{novelty}=\frac{|P_{\mathrm{cur}}\setminus P_{\mathrm{seen}}|}"
        r"{|P_{\mathrm{cur}}|}$",
    "f5_perm.png":
        r"$p=\frac{\mathrm{count}\left(|\bar{\Delta}^{*}|\geq|\bar{\Delta}|\right)}"
        r"{\binom{n_{1}+n_{2}}{n_{1}}}$",
    "f6_power.png":
        r"$p\leftarrow p\cdot\left(k_{1}\mathrm{HS}\frac{N_{\mathrm{new}}}{N_{\mathrm{old}}+N_{\mathrm{new}}}"
        r"+k_{2}\right)\leq 0.95p$",
}

for name, tex in FORMULAS.items():
    try:
        p = render(tex, name)
        print("%-22s %5.0f KB" % (name, os.path.getsize(p) / 1024))
    except Exception as e:
        print("FAIL", name, str(e)[:60])
