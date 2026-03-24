from pathlib import Path
import argparse

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATA_PATH = DATA_DIR / "Bank Customer Churn Prediction.csv"
REPORTS_DIR = PROJECT_ROOT / "reports" / "eda"


def _resolve_data_path() -> Path:
	if DEFAULT_DATA_PATH.exists():
		return DEFAULT_DATA_PATH

	csv_candidates = sorted(DATA_DIR.glob("*.csv"))
	if len(csv_candidates) == 1:
		return csv_candidates[0]

	raise FileNotFoundError(
		"Could not find the dataset CSV. Expected: "
		f"{DEFAULT_DATA_PATH} (or exactly 1 CSV in {DATA_DIR})."
	)


def _pick_column(df: pd.DataFrame, *candidates: str) -> str:
	for candidate in candidates:
		if candidate in df.columns:
			return candidate
	raise KeyError(
		f"None of these columns exist: {list(candidates)}. Available columns: {list(df.columns)}"
	)


def _pick_column_ci(df: pd.DataFrame, *candidates: str) -> str:
	columns_by_lower = {str(col).lower(): str(col) for col in df.columns}
	for candidate in candidates:
		key = candidate.lower()
		if key in columns_by_lower:
			return columns_by_lower[key]
	raise KeyError(
		f"None of these columns exist (case-insensitive): {list(candidates)}. Available columns: {list(df.columns)}"
	)


def _safe_mkdir(path: Path) -> None:
	path.mkdir(parents=True, exist_ok=True)


def _generate_plots(
	df: pd.DataFrame,
	*,
	churn_col: str,
	active_col: str,
	balance_col: str,
	save_dir: Path,
	show: bool,
) -> None:
	try:
		import matplotlib.pyplot as plt
		import seaborn as sns
	except ModuleNotFoundError as exc:
		print(
			"\nPlotting skipped (missing dependency). Install with:\n"
			"  .\\venv\\Scripts\\python.exe -m pip install matplotlib seaborn\n"
			f"Missing: {exc.name}"
		)
		return

	_safe_mkdir(save_dir)
	sns.set_theme(style="whitegrid")

	# 1) Churn rate by country (if present)
	try:
		country_col = _pick_column_ci(df, "country", "geography")
		churn_rate_by_country = df.groupby(country_col)[churn_col].mean().sort_values(ascending=False)
		plt.figure(figsize=(8, 4.5))
		ax = sns.barplot(x=churn_rate_by_country.index, y=churn_rate_by_country.values)
		ax.set_title("Churn Rate by Country")
		ax.set_xlabel(country_col)
		ax.set_ylabel(f"Mean({churn_col})")
		plt.tight_layout()
		out = save_dir / "churn_rate_by_country.png"
		plt.savefig(out, dpi=160)
		if show:
			plt.show()
		plt.close()
		print(f"Saved: {out}")
	except KeyError:
		pass

	# 2) Churn rate by gender (if present)
	try:
		gender_col = _pick_column_ci(df, "gender", "sex")
		churn_rate_by_gender = df.groupby(gender_col)[churn_col].mean().sort_values(ascending=False)
		plt.figure(figsize=(6, 4))
		ax = sns.barplot(x=churn_rate_by_gender.index, y=churn_rate_by_gender.values)
		ax.set_title("Churn Rate by Gender")
		ax.set_xlabel(gender_col)
		ax.set_ylabel(f"Mean({churn_col})")
		plt.tight_layout()
		out = save_dir / "churn_rate_by_gender.png"
		plt.savefig(out, dpi=160)
		if show:
			plt.show()
		plt.close()
		print(f"Saved: {out}")
	except KeyError:
		pass

	# 3) Balance distribution by churn
	plt.figure(figsize=(7, 4.5))
	ax = sns.histplot(data=df, x=balance_col, hue=churn_col, bins=40, element="step", stat="density", common_norm=False)
	ax.set_title(f"{balance_col} Distribution by {churn_col}")
	plt.tight_layout()
	out = save_dir / "balance_distribution_by_churn.png"
	plt.savefig(out, dpi=160)
	if show:
		plt.show()
	plt.close()
	print(f"Saved: {out}")

	# 4) Churn vs activity
	activity_rate = df.groupby(active_col)[churn_col].mean().sort_index()
	plt.figure(figsize=(6, 4))
	ax = sns.barplot(x=activity_rate.index, y=activity_rate.values)
	ax.set_title(f"Churn Rate by {active_col}")
	ax.set_xlabel(active_col)
	ax.set_ylabel(f"Mean({churn_col})")
	plt.tight_layout()
	out = save_dir / "churn_rate_by_activity.png"
	plt.savefig(out, dpi=160)
	if show:
		plt.show()
	plt.close()
	print(f"Saved: {out}")

	# 5) Correlation heatmap (numeric)
	numeric_df = df.select_dtypes(include="number")
	if not numeric_df.empty:
		plt.figure(figsize=(10, 7))
		corr = numeric_df.corr(numeric_only=True)
		ax = sns.heatmap(corr, cmap="coolwarm", center=0, square=False)
		ax.set_title("Numeric Feature Correlation")
		plt.tight_layout()
		out = save_dir / "correlation_heatmap.png"
		plt.savefig(out, dpi=160)
		if show:
			plt.show()
		plt.close()
		print(f"Saved: {out}")


def main() -> None:
	parser = argparse.ArgumentParser(description="Simple EDA for the bank churn dataset")
	parser.add_argument("--show", action="store_true", help="Show plots in a window (also saves PNGs).")
	parser.add_argument(
		"--save-dir",
		type=str,
		default=str(REPORTS_DIR),
		help="Directory to save plots (default: reports/eda)",
	)
	args = parser.parse_args()

	# Load dataset
	data_path = _resolve_data_path()
	df = pd.read_csv(data_path)

	print("Loaded:", data_path)
	print("Dataset shape:", df.shape)
	print("\nFirst 5 rows:")
	print(df.head())

	churn_col = _pick_column(df, "Exited", "churn")
	active_col = _pick_column(df, "IsActiveMember", "active_member")
	balance_col = _pick_column(df, "Balance", "balance")

	print("\nUsing columns:")
	print({"churn": churn_col, "active_member": active_col, "balance": balance_col})

	print("\nChurn distribution:")
	print(df[churn_col].value_counts(normalize=True))

	print("\nChurn vs Activity:")
	print(pd.crosstab(df[active_col], df[churn_col], normalize="index"))

	print("\nAverage balance by churn:")
	print(df.groupby(churn_col)[balance_col].mean())

	print("\nGenerating plots...")
	_generate_plots(
		df,
		churn_col=churn_col,
		active_col=active_col,
		balance_col=balance_col,
		save_dir=Path(args.save_dir),
		show=args.show,
	)


if __name__ == "__main__":
	main()
