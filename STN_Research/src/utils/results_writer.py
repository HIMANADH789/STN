"""
STN+ Results Writer
Writes results to JSON, LaTeX tables, and figures for conference-quality output.
"""
import os
import json
import numpy as np
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PHASE1_DIR = os.path.join(PROJECT_ROOT, "phase_1")


class ResultsWriter:
    """Writes experiment results in multiple formats."""
    
    def __init__(self, experiment_name):
        self.experiment_name = experiment_name
        self.results_dir = os.path.join(PHASE1_DIR, "reports", experiment_name)
        os.makedirs(self.results_dir, exist_ok=True)
    
    def write_json(self, name, data):
        """Write a JSON results file."""
        path = os.path.join(self.results_dir, f"{name}.json")
        with open(path, 'w') as f:
            json.dump(data, f, indent=2, default=_json_default)
        return path
    
    def write_latex_table(self, name, headers, rows, caption="", label=""):
        """
        Write a LaTeX-formatted table.
        
        Args:
            name: Filename (without extension)
            headers: List of column headers
            rows: List of lists (each inner list is a row)
            caption: Table caption
            label: LaTeX label
        """
        path = os.path.join(self.results_dir, f"{name}.tex")
        
        ncols = len(headers)
        col_spec = "l" + "c" * (ncols - 1)
        
        lines = []
        lines.append("\\begin{table}[htbp]")
        lines.append("\\centering")
        if caption:
            lines.append(f"\\caption{{{caption}}}")
        if label:
            lines.append(f"\\label{{{label}}}")
        lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
        lines.append("\\toprule")
        lines.append(" & ".join(str(h) for h in headers) + " \\\\")
        lines.append("\\midrule")
        
        for row in rows:
            formatted = []
            for val in row:
                if isinstance(val, float):
                    formatted.append(f"{val:.4f}")
                else:
                    formatted.append(str(val))
            lines.append(" & ".join(formatted) + " \\\\")
        
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}")
        
        with open(path, 'w') as f:
            f.write("\n".join(lines))
        return path
    
    def write_mean_std_table(self, name, headers, results_dict, caption="", label=""):
        """
        Write a table with mean±std formatting.
        
        Args:
            results_dict: {row_name: {metric_name: [values_across_seeds]}}
        """
        path = os.path.join(self.results_dir, f"{name}.tex")
        
        ncols = len(headers)
        col_spec = "l" + "c" * (ncols - 1)
        
        lines = []
        lines.append("\\begin{table}[htbp]")
        lines.append("\\centering")
        if caption:
            lines.append(f"\\caption{{{caption}}}")
        if label:
            lines.append(f"\\label{{{label}}}")
        lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
        lines.append("\\toprule")
        lines.append(" & ".join(str(h) for h in headers) + " \\\\")
        lines.append("\\midrule")
        
        for row_name, metrics in results_dict.items():
            cells = [row_name]
            for metric_name in headers[1:]:
                values = metrics.get(metric_name, [])
                if len(values) > 0:
                    mean = np.mean(values)
                    std = np.std(values)
                    cells.append(f"${mean:.4f} \\pm {std:.4f}$")
                else:
                    cells.append("—")
            lines.append(" & ".join(cells) + " \\\\")
        
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}")
        
        with open(path, 'w') as f:
            f.write("\n".join(lines))
        return path
    
    def write_summary(self, summary_dict):
        """Write a human-readable summary text file."""
        path = os.path.join(self.results_dir, "summary.txt")
        with open(path, 'w') as f:
            f.write(f"STN+ Experiment: {self.experiment_name}\n")
            f.write(f"Generated: {datetime.now().isoformat()}\n")
            f.write("=" * 60 + "\n\n")
            for key, value in summary_dict.items():
                f.write(f"{key}: {value}\n")
        return path


def aggregate_seed_results(results_per_seed):
    """
    Aggregate results across seeds.
    
    Args:
        results_per_seed: list of dicts, each dict has metric_name -> value
        
    Returns:
        dict: metric_name -> {"mean": float, "std": float, "values": list}
    """
    if not results_per_seed:
        return {}
    
    all_metrics = set()
    for r in results_per_seed:
        all_metrics.update(r.keys())
    
    aggregated = {}
    for metric in all_metrics:
        values = [r[metric] for r in results_per_seed if metric in r]
        aggregated[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "values": [float(v) for v in values],
        }
    return aggregated


def compute_statistical_tests(values_a, values_b):
    """
    Compute paired t-test and Wilcoxon signed-rank test.
    
    Args:
        values_a: list of values for method A (across seeds)
        values_b: list of values for method B (across seeds)
        
    Returns:
        dict with test results
    """
    from scipy import stats
    
    a = np.array(values_a)
    b = np.array(values_b)
    diff = a - b
    
    results = {
        "mean_diff": float(np.mean(diff)),
        "std_diff": float(np.std(diff)),
    }
    
    # Paired t-test
    if len(a) >= 2:
        t_stat, t_pval = stats.ttest_rel(a, b)
        results["paired_t_stat"] = float(t_stat)
        results["paired_t_pval"] = float(t_pval)
        
        # 95% confidence interval for the mean difference
        n = len(diff)
        se = np.std(diff, ddof=1) / np.sqrt(n)
        t_crit = stats.t.ppf(0.975, df=n-1)
        results["ci_95_lower"] = float(np.mean(diff) - t_crit * se)
        results["ci_95_upper"] = float(np.mean(diff) + t_crit * se)
    
    # Wilcoxon signed-rank test
    if len(a) >= 5:
        try:
            w_stat, w_pval = stats.wilcoxon(a, b)
            results["wilcoxon_stat"] = float(w_stat)
            results["wilcoxon_pval"] = float(w_pval)
        except ValueError:
            results["wilcoxon_stat"] = None
            results["wilcoxon_pval"] = None
    
    # Effect size (Cohen's d)
    pooled_std = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    if pooled_std > 0:
        results["cohens_d"] = float(np.mean(diff) / pooled_std)
    else:
        results["cohens_d"] = 0.0
    
    return results


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
