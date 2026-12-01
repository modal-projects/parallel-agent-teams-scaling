"""Table "a_N" (tab:an, Appendix A): the expected maximum of N standard normals, exact and two approximations, and
the mean gain a cost-10 method needs at budgets 20..1000 (the sentence below Equation 9). No data."""
from ..normal_model import a, blom, leading, required_mean_gain
from ..style import save_table

NS = (2, 10, 20, 100, 200)


def main():
    row = lambda label, f: label + " & " + " & ".join(f"{f(n):.3f}" for n in NS) + r" \\"
    tex = "\n".join([r"\begin{tabular}{lccccc}", r"\toprule", "$N$ & " + " & ".join(map(str, NS)) + r" \\", r"\midrule",
                     row(r"Exact $a_N$", a), row(r"$\Phi^{-1}\big((N-0.375)/(N+0.25)\big)$", blom),
                     row(r"$\sqrt{2\ln N}$", leading), r"\bottomrule", r"\end{tabular}"]) + "\n"
    save_table(tex, "tab_an")
    print("a_N:", {n: round(a(n), 3) for n in NS})
    print("required mean gain (sigma units) for cost 10:",
          {b: round(required_mean_gain(b, 10), 2) for b in (20, 50, 100, 200, 1000)})


if __name__ == "__main__":
    main()
