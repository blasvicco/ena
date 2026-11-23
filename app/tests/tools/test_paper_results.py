"""Tests for paper_results.py: every number the paper quotes is generated from the study outputs."""

# General imports
import math
import os

# Libs imports
import pandas as pd
import pytest

# App imports
from helpers import step
from tools.paper_stats import (
	ALPHA,
	MINUS,
	clopper_pearson,
	cohens_dz,
	detectable_d,
	format_p,
	holm,
	holm_family,
	mcnemar_p,
	mean_cell,
	mean_std_cell,
	paired_ci,
	paired_p,
	paired_samples,
	planned_detectable_d,
	replicates_for_power,
	welch_p,
)
from tools.paper_config import APP_DIR
from tools.paper_results import (
	ABLATION_FAMILY,
	DETECTION_ABLATION_DIR,
	SACD_DIR,
	STUDIES,
	ablation_family_table,
	archive_size_entries,
	comparison_table,
	detection_total_entries,
	seed_entries,
	value_slug,
	variant_skills,
	detection_ablation_entries,
	cartpole_check_entries,
	chirp_ablation_table,
	comparison_entries,
	family_entries,
	compute_ratio_entries,
	candidate_share_entries,
	episode_count_entries,
	compute_rank_entries,
	controller_entries,
	controller_verdict,
	detection_entries,
	detection_table,
	parse_training_times,
	reliability_figure,
	TEST_METRICS,
	PAPER_CAPTION_CASE,
	_write,
	parse_paper,
	slug,
	results_table,
	selection_comparisons,
	summary_entries,
	welch_total_entries,
	with_reference_rows,
	write_macros,
)
from tools.replicates import OUTPUTS_DIR


def _results(rows: list, phase: str = "Test") -> dict:
	"""An aggregate_metrics-style {phase: [per-replicate DataFrames]} from (exp, agent, metrics) rows."""
	frames = [pd.DataFrame([{"Agent": agent, "Exp": exp, **metrics}]) for exp, agent, metrics in rows]
	return {phase: frames}


@pytest.mark.parametrize(
	"metric, expected",
	[
		("Reliability (%)", "rel"),
		("Stability Gap (↓)", "gap"),
		("Efficiency (Score/s)", "eff"),
		("Mars-Light Avg", "Mars-Light"),
		("Total Candidate Env-Steps", "candsteps"),
		("Jupiter-Heavy:steps", "Jupiter-Heavy:steps"),
	],
)
def test_slug_gives_short_stable_metric_keys(metric, expected) -> None:
	"""Macro keys must be short and free of characters LaTeX can't put in a control-sequence name."""
	with step("Act/Assert: the slug."):
		assert slug(metric) == expected


@pytest.mark.parametrize("p_value, expected", [(0.0004, "<0.001"), (0.0123, "0.012"), (0.5, "0.500"), (float("nan"), "n/a")])
def test_format_p(p_value, expected) -> None:
	"""p-values below 0.001 are bounded, others shown to 3 decimals."""
	with step("Act/Assert: formatted."):
		assert format_p(p_value) == expected


def test_welch_p_separates_clear_differences_and_handles_degenerate_samples() -> None:
	"""Welch's t-test: tiny p for disjoint samples, large for identical ones; 1 for two equal constants; NaN if n < 2."""
	with step("Act/Assert: the four cases."):
		assert welch_p([90, 91, 92, 93], [40, 41, 42, 43]) < 0.001
		assert welch_p([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)
		assert welch_p([5, 5, 5], [5, 5, 5]) == 1.0
		assert math.isnan(welch_p([1], [2, 3]))


def test_parse_training_times_reads_seconds_and_env_steps(tmp_path) -> None:
	"""Each agent's training-time line gives its seconds and env-steps."""
	with step("Arrange: an outputs.txt training-time block."):
		path = tmp_path / "outputs.txt"
		path.write_text(
			"  --- Training Performance vs Time ---\n"
			"  ENA-Combined: 3696.76 seconds, 7,519,387 env-steps\n"
			"  Random: 217.83 seconds, 32,262 env-steps\n\nTraining:\n",
			encoding="utf-8",
		)

	with step("Act/Assert: seconds and env-steps per agent."):
		assert parse_training_times(str(path)) == {"ENA-Combined": (3696.76, 7519387), "Random": (217.83, 32262)}


def test_summary_entries_give_mean_std_and_replicate_count() -> None:
	"""One mean/std pair per study/agent/phase/metric, plus the study's replicate count."""
	with step("Arrange: two replicates of two agents."):
		results = _results(
			[
				("exp_1", "ENA", {"Reliability (%)": 90.0, "Mars-Light Avg": 480.0}),
				("exp_1", "PPO", {"Reliability (%)": 70.0, "Mars-Light Avg": 490.0}),
				("exp_2", "ENA", {"Reliability (%)": 94.0, "Mars-Light Avg": 470.0}),
				("exp_2", "PPO", {"Reliability (%)": 80.0, "Mars-Light Avg": 500.0}),
			]
		)

	with step("Act: summarize."):
		entries = summary_entries("challenge", results)

	with step("Assert: formatted means, sample std, and n."):
		assert entries["challenge/n"] == "2"
		assert entries["challenge/ENA/test/rel/mean"] == "92.0"
		assert entries["challenge/ENA/test/rel/std"] == "2.8"
		assert entries["challenge/PPO/test/Mars-Light/mean"] == "495.0"


def test_comparison_entries_give_paired_p_and_difference() -> None:
	"""For each pair and metric: the paired p-value and the mean of the within-replicate differences (b - a)."""
	with step("Arrange: clearly different reliabilities, the differences varying around 20."):
		rows = [(f"exp_{index}", "ENA", {"Reliability (%)": 90.0 + index % 3}) for index in range(10)]
		rows += [(f"exp_{index}", "PPO", {"Reliability (%)": 70.0 + (2 * index) % 3}) for index in range(10)]
		results = _results(rows)

	with step("Act: compare PPO -> ENA on reliability."):
		entries = comparison_entries("challenge", results, "PPO", results, "ENA", "Test", ["Reliability (%)"])

	with step("Assert: keyed by both agents, the metric, p and diff."):
		assert entries["challenge/PPO-vs-ENA/test/rel/p"] == "$p<0.001$"
		assert entries["challenge/PPO-vs-ENA/test/rel/diff"] == "+20.0"


def test_write_macros_writes_one_resdef_per_entry_sorted(tmp_path) -> None:
	"""A generated, do-not-edit file of \\resdef{key}{value} lines, sorted for stable diffs."""
	with step("Act: write two entries."):
		path = tmp_path / "results.tex"
		write_macros({"b/key": "2", "a/key": "<0.001"}, str(path))

	with step("Assert: header and sorted lines; '<' made safe for text mode."):
		text = path.read_text(encoding="utf-8")
		assert text.startswith("% GENERATED")
		assert text.index("\\resdef{a/key}{\\textless{}0.001}") < text.index("\\resdef{b/key}{2}")


def test_results_table_has_one_row_per_agent_with_mean_and_std() -> None:
	"""Appendix table: per-environment mean return and reliability mean +- std, agents in the given order."""
	with step("Arrange: one agent, two replicates."):
		results = _results(
			[
				("exp_1", "ENA-Combined", {"Mars-Light Avg": 480.0, "Reliability (%)": 90.0}),
				("exp_2", "ENA-Combined", {"Mars-Light Avg": 470.0, "Reliability (%)": 94.0}),
			]
		)

	with step("Act: build the table."):
		columns = [("Mars-Light Avg", "Mars-Light", mean_cell), ("Reliability (%)", "Reliability (\\%)", mean_std_cell)]
		table = results_table("ablation", results, "Test", ["ENA-Combined"], columns, caption="Test", label="tab:test")

	with step("Assert: header, the row, the label, and a width cap so it never overflows the column."):
		assert "Mars-Light" in table
		assert "ENA-Combined & 475.0 & 92.0 $\\pm$ 2.8 \\\\" in table
		assert "\\label{tab:test}" in table
		assert "\\begin{adjustbox}{max width=\\columnwidth}" in table


def test_reliability_figure_writes_a_vector_figure_with_one_box_per_agent(tmp_path, monkeypatch) -> None:
	"""Per-replicate test reliability, one box (plus the replicates as dots) per agent, in the given order."""
	with step("Arrange: three replicates of two agents; keep the figure instead of closing it."):
		rows = [(f"exp_{index}", agent, {"Reliability (%)": value + index}) for index in range(3) for agent, value in (("A", 30.0), ("B", 90.0))]
		figures = []
		monkeypatch.setattr("tools.paper_figures.plt.close", figures.append)

	with step("Act: draw it."):
		path = reliability_figure(_results(rows), ["A", "B"], str(tmp_path / "rel.pdf"))

	with step("Assert: a non-empty PDF; the x labels are the agents in order."):
		assert (tmp_path / "rel.pdf").stat().st_size > 0 and path.endswith("rel.pdf")
		assert [label.get_text() for label in figures[0].axes[0].get_xticklabels()] == ["A", "B"]


def _detection_summary():
	"""A detection_stats.summarize()-style frame: one agent, a training and a test phase."""
	rows = [
		("ENA-Combined", "train", "Earth-Standard", "unrecognized", 0.0, 0.0, 6),
		("ENA-Combined", "train", "Earth-Standard", "changes", 1.5, 0.5, 6),
		("ENA-Combined", "train", "Earth-Standard", "first_change", 0.0, 0.0, 6),
		("ENA-Combined", "train", "Earth-Standard", "niches", 1.5, 0.5, 6),
		("ENA-Combined", "test", "Brown-dwarf", "unrecognized", 95.7, 8.7, 6),
		("ENA-Combined", "test", "Brown-dwarf", "changes", 15.8, 21.4, 6),
	]
	return pd.DataFrame(rows, columns=["agent", "phase", "env_id", "metric", "mean", "std", "n"])


def test_detection_entries_give_mean_and_std_per_agent_phase_env_metric() -> None:
	"""Keys study/agent/detect/phase/env/metric/{mean,std}, values to one decimal."""
	with step("Act: build the entries."):
		entries = detection_entries("ablation", _detection_summary())

	with step("Assert: Brown-dwarf's unrecognized share and Earth's niches, mean and std."):
		assert entries["ablation/ENA-Combined/detect/test/Brown-dwarf/unrec/mean"] == "95.7"
		assert entries["ablation/ENA-Combined/detect/test/Brown-dwarf/unrec/std"] == "8.7"
		assert entries["ablation/ENA-Combined/detect/train/Earth-Standard/niches/mean"] == "1.5"
		assert entries["ablation/ENA-Combined/detect/train/Earth-Standard/firstchange/mean"] == "0.0"


def test_detection_table_has_one_row_per_agent_phase_and_environment() -> None:
	"""Rows: training phases then test phases; metrics a phase doesn't have (niches at test, no change) print as --."""
	with step("Act: render the table."):
		table = detection_table(_detection_summary(), ["ENA-Combined"], "Recognition", "tab:detection")

	with step("Assert: both rows, with mean ± std, -- where a value is missing, and the label."):
		assert "ENA-Combined & Training & Earth & 0.0 $\\pm$ 0.0 & 1.5 $\\pm$ 0.5 & 0.0 $\\pm$ 0.0 & 1.5 $\\pm$ 0.5 \\\\" in table
		assert "ENA-Combined & Test & Brown & 95.7 $\\pm$ 8.7 & 15.8 $\\pm$ 21.4 & -- & -- \\\\" in table
		assert table.index("Training & Earth") < table.index("Test & Brown")
		assert "\\label{tab:detection}" in table


def test_paired_ci_brackets_the_mean_difference_as_scipy_does() -> None:
	"""95% interval of the mean of b - a over the pairs: scipy's paired interval, around +20 and excluding 0."""
	with step("Act: two samples about 20 apart, pair by pair."):
		low, high = paired_ci([70.0, 71.0, 72.0, 70.0, 71.0], [90.0, 92.0, 91.0, 91.0, 90.0])

	with step("Assert: scipy's interval, which contains +20 and not 0; no interval for constant differences."):
		assert (low, high) == pytest.approx((18.7583, 21.2417), abs=1e-4)
		assert all(math.isnan(bound) for bound in paired_ci([1.0, 2.0], [3.0, 4.0]))


def test_paired_tests_match_replicates_by_index_and_drop_unmatched_ones() -> None:
	"""Replicate i of each agent is the same seeded run up to the agent's difference: compare within replicate."""
	with step("Arrange: b = a + about 1 in every shared replicate (a's spread is huge), plus one unmatched replicate each."):
		values_a = pd.Series([10.0, 50.0, 30.0, 90.0], index=["exp_1", "exp_2", "exp_3", "exp_4"])
		values_b = pd.Series([0.0, 31.1, 11.2, 50.9], index=["exp_9", "exp_3", "exp_1", "exp_2"])

	with step("Act/Assert: three pairs, matched by replicate whatever the order; a constant-ish gain is significant."):
		sample_a, sample_b = paired_samples(values_a, values_b)
		assert len(sample_a) == 3 and (sample_b - sample_a) == pytest.approx([1.2, 0.9, 1.1])
		assert paired_p(values_a, values_b) < 0.01
		assert welch_p(sample_a, sample_b) > 0.5  # unpaired, the same pairs hide the gain


def test_paired_tests_handle_degenerate_samples() -> None:
	"""Constant differences: p 1 for none, 0 for a constant gain; fewer than 2 pairs: NaN; sequences of unequal length: an error."""
	with step("Act/Assert: the degenerate cases."):
		assert paired_p([1.0, 2.0], [1.0, 2.0]) == 1.0
		assert paired_p([1.0, 2.0], [3.0, 4.0]) == 0.0
		assert math.isnan(paired_p([1.0], [2.0]))
		with pytest.raises(ValueError):
			paired_samples([1.0, 2.0], [1.0])


def test_cohens_dz_is_the_mean_difference_over_its_standard_deviation() -> None:
	"""d_z = mean(b - a) / sd(b - a)."""
	with step("Act/Assert: differences 1 and 3 (mean 2, sd sqrt 2); no spread gives NaN."):
		assert cohens_dz([0.0, 0.0], [1.0, 3.0]) == pytest.approx(math.sqrt(2))
		assert math.isnan(cohens_dz([0.0, 1.0], [2.0, 3.0]))


def test_power_helpers_give_the_paired_effect_and_the_pre_run_power_analysis() -> None:
	"""At n = 30, alpha 0.05/7 and power 0.8: the pre-run, two-group analysis detects d = 0.94; the paired test d_z = 0.69."""
	with step("Act/Assert: detectable effects at 30, and replicates needed for them."):
		assert planned_detectable_d(30, 0.05 / 7) == pytest.approx(0.94, abs=0.01)
		assert detectable_d(30, 0.05 / 7) == pytest.approx(0.69, abs=0.01)
		assert replicates_for_power(detectable_d(30, 0.05 / 7), 0.05 / 7) == 30
		assert replicates_for_power(0.0, 0.05) is None


def test_holm_family_counts_the_decisions_welch_s_test_keeps() -> None:
	"""A within-replicate gain hidden by the spread across replicates: paired significant, Welch not; a clear gap: both."""
	with step("Arrange: one comparison only the paired test resolves, one both resolve."):
		spread = pd.Series([10.0, 50.0, 30.0, 90.0, 70.0], index=[f"exp_{index}" for index in range(5)])
		hidden = (spread, spread + pd.Series([1.0, 1.2, 0.9, 1.1, 1.0], index=spread.index))
		clear = (spread, spread + 100 + pd.Series([1.0, -1.0, 2.0, 0.0, 1.0], index=spread.index))

	with step("Act: the family."):
		adjusted, agree = holm_family([hidden, clear])

	with step("Assert: both significant paired; Welch keeps only the clear one."):
		assert all(p_value < ALPHA for p_value in adjusted)
		assert agree == 1


def test_holm_adjusts_ordered_p_values_and_keeps_them_monotone() -> None:
	"""Holm: k-th smallest p times (m - k + 1), running maximum, capped at 1; original order kept."""
	with step("Act/Assert: three p-values."):
		assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
		assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_comparison_entries_also_give_the_interval_effect_size_and_replicates_needed() -> None:
	"""Each comparison carries what a reader needs to judge it: CI, d, and n for 80% power at the family's alpha."""
	with step("Arrange: clearly different reliabilities."):
		rows = [(f"exp_{index}", "ENA", {"Reliability (%)": 90.0 + index % 3}) for index in range(10)]
		rows += [(f"exp_{index}", "PPO", {"Reliability (%)": 70.0 + (2 * index) % 3}) for index in range(10)]
		results = _results(rows)

	with step("Act: compare PPO -> ENA."):
		entries = comparison_entries("challenge", results, "PPO", results, "ENA", "Test", ["Reliability (%)"])

	with step("Assert: interval around +20, a large d, and few replicates needed."):
		key = "challenge/PPO-vs-ENA/test/rel"
		assert float(entries[f"{key}/ci/low"]) < 20.0 < float(entries[f"{key}/ci/high"])
		assert float(entries[f"{key}/d"]) > 5
		assert int(entries[f"{key}/nreq"]) <= 5


def test_ablation_family_entries_give_holm_p_for_the_planned_comparisons_and_the_detectable_effect() -> None:
	"""The planned comparisons are one family: Holm-adjusted p per pair, plus the smallest d detectable at this n."""
	with step("Arrange: 30 replicates; Combined far above NoSkill, HoF equal to NoSkill."):
		rows = []
		for index in range(30):
			rows.append((f"exp_{index}", "ENA-NoSkill", {"Reliability (%)": 40.0 + index % 5}))
			rows.append((f"exp_{index}", "ENA-HoF", {"Reliability (%)": 40.0 + (index + 2) % 5}))
		results = _results(rows)

	with step("Act: the family entries for two pairs."):
		entries = family_entries("ablation", results, [("ENA-NoSkill", "ENA-HoF"), ("ENA-HoF", "ENA-NoSkill")])

	with step("Assert: a Holm p per pair; the detectable d_z (and the pre-run d) at n = 30 for a family of 2; Welch agrees."):
		assert entries["ablation/ENA-NoSkill-vs-ENA-HoF/test/rel/pholm"] == "$p=1.000$"
		assert entries["ablation/mde"] == f"{detectable_d(30, 0.05 / 2):.2f}"
		assert entries["ablation/plannedmde"] == f"{planned_detectable_d(30, 0.05 / 2):.2f}"
		assert entries["ablation/family"] == "2"
		assert (entries["ablation/welch/agree"], entries["ablation/welch/planned"]) == ("2", "2")


@pytest.mark.parametrize(
	"rel_diff, rel_p, steps_diff, steps_p, qualifies",
	[
		(+6.0, 0.01, 0.0, 1.0, True),  # (a) significantly higher reliability
		(+6.0, 0.20, -1e6, 0.001, True),  # (b) not significantly lower, significantly cheaper
		(-6.0, 0.01, -1e6, 0.001, False),  # cheaper but significantly worse
		(+6.0, 0.20, +1e6, 0.001, False),  # neither
	],
)
def test_controller_verdict_applies_the_pre_registered_rule(rel_diff, rel_p, steps_diff, steps_p, qualifies) -> None:
	"""Adopt an alternative if reliability is significantly higher, or not significantly lower with significantly fewer candidate steps."""
	with step("Act: one alternative's Holm-adjusted outcomes."):
		verdict = controller_verdict({"Alt": {"rel": (rel_diff, rel_p), "candsteps": (steps_diff, steps_p), "rel_mean": 80.0}})

	with step("Assert: adopted only when the rule holds; otherwise the linear ramp stays."):
		assert verdict == ("Alt" if qualifies else "linear ramp")


def test_controller_verdict_prefers_the_more_reliable_of_two_qualifying_alternatives() -> None:
	"""Both qualify: the one with the higher mean test reliability is adopted."""
	with step("Act/Assert: B is more reliable."):
		outcomes = {
			"A": {"rel": (+5.0, 0.01), "candsteps": (0.0, 1.0), "rel_mean": 85.0},
			"B": {"rel": (+7.0, 0.01), "candsteps": (0.0, 1.0), "rel_mean": 87.0},
		}
		assert controller_verdict(outcomes) == "B"


def test_controller_entries_give_holm_paired_p_per_alternative_and_the_verdict() -> None:
	"""Holm over the alternatives per metric on paired p, Welch's agreement, and the generated verdict."""
	with step("Arrange: 10 paired replicates; Alt is 10 points more reliable and cheaper."):
		reference = _results([(f"exp_{index}", "Ref", {"Reliability (%)": 70.0 + index % 3}) for index in range(10)])
		reference["Compute Cost"] = [
			pd.DataFrame([{"Agent": "Ref", "Exp": f"exp_{index}", "Total Candidate Env-Steps": 1000.0 + index}]) for index in range(10)
		]
		alternative = _results([(f"exp_{index}", "Alt", {"Reliability (%)": 80.0 + index % 3}) for index in range(10)])
		alternative["Compute Cost"] = [
			pd.DataFrame([{"Agent": "Alt", "Exp": f"exp_{index}", "Total Candidate Env-Steps": 900.0 + index}]) for index in range(10)
		]

	with step("Act: build the entries for the single alternative."):
		entries = controller_entries(reference, "Ref", alternative, ["Alt"])

	with step("Assert: Holm p for reliability, the family size, Welch's agreement over both metrics, the verdict."):
		assert entries["controller/Ref-vs-Alt/test/rel/pholm"] == "$p<0.001$"
		assert entries["controller/family"] == "1"
		assert (entries["controller/welch/agree"], entries["controller/welch/planned"]) == ("2", "2")
		assert entries["controller/verdict"] == "Alt"


def test_with_reference_rows_adds_another_studys_rows_for_the_same_replicates_only() -> None:
	"""A study reusing another's runs of the same configuration takes those agents' rows for its own replicates."""
	with step("Arrange: the study ran exp_1; the reference study has exp_1 and exp_2 of two agents."):
		study = {"Test": [pd.DataFrame([{"Agent": "Full", "Exp": "exp_1", "Reliability (%)": 90.0}])]}
		reference = {
			"Test": [
				pd.DataFrame([{"Agent": agent, "Exp": exp, "Reliability (%)": 80.0} for agent in ("Ramp", "Other")]) for exp in ("exp_1", "exp_2")
			]
		}
		for frame, exp in zip(reference["Test"], ("exp_1", "exp_2")):
			frame["Exp"] = exp

	with step("Act: merge Ramp's rows."):
		merged = with_reference_rows(study, reference, ["Ramp"])

	with step("Assert: Full and Ramp from exp_1 only; Other left out."):
		pooled = pd.concat(merged["Test"])
		assert sorted(zip(pooled["Agent"], pooled["Exp"])) == [("Full", "exp_1"), ("Ramp", "exp_1")]


def test_compute_ratio_entries_divide_candidate_steps_of_the_same_replicate() -> None:
	"""How many times more candidate steps full search spends than the ramp, and the ramp than zero."""
	with step("Arrange: one replicate's compute-cost rows."):
		results = {
			"Compute Cost": [
				pd.DataFrame(
					[
						{"Agent": "Full", "Exp": "exp_1", "Total Candidate Env-Steps": "48,000,000"},
						{"Agent": "Ramp", "Exp": "exp_1", "Total Candidate Env-Steps": "4,000,000"},
						{"Agent": "Zero", "Exp": "exp_1", "Total Candidate Env-Steps": "30,000"},
					]
				)
			]
		}

	with step("Act/Assert: 12x and 133x."):
		entries = compute_ratio_entries(results, full="Full", ramp="Ramp", zero="Zero")
		assert entries["compute/ratio/full-ramp"] == "12"
		assert entries["compute/ratio/ramp-zero"] == "133"


def test_compute_rank_entries_place_the_single_full_run_within_the_rams_replicates() -> None:
	"""Descriptive only: how many of the ramp's replicates reached at least full search's reliability."""
	with step("Arrange: full search at 90; ramp replicates at 70, 85, 90, 95."):
		full = {"Test": [pd.DataFrame([{"Agent": "Full", "Exp": "exp_1", "Reliability (%)": 90.0}])]}
		ramp = {
			"Test": [
				pd.DataFrame([{"Agent": "Ramp", "Exp": f"exp_{index}", "Reliability (%)": value}])
				for index, value in enumerate((70.0, 85.0, 90.0, 95.0))
			]
		}

	with step("Act/Assert: 2 of 4 ramp replicates reached 90 or more."):
		entries = compute_rank_entries(full, "Full", ramp, "Ramp")
		assert entries["compute/rank/atleast"] == "2"
		assert entries["compute/rank/of"] == "4"


def test_candidate_share_entries_give_the_share_of_training_steps_spent_on_candidates_per_replicate() -> None:
	"""Per replicate candidate steps / training steps, then mean and std across replicates, in percent."""
	with step("Arrange: two replicates spending 80% and 90% of their training steps on candidates."):
		results = {
			"Compute Cost": [
				pd.DataFrame([{"Agent": "ENA", "Exp": exp, "Total Candidate Env-Steps": candidates}])
				for exp, candidates in (("exp_1", "6,000,000"), ("exp_2", "6,750,000"))
			],
			"Adaptation": [pd.DataFrame([{"Agent": "ENA", "Exp": exp, "Train-Env-Steps": "7,500,000"}]) for exp in ("exp_1", "exp_2")],
		}

	with step("Act/Assert: mean 85.0, std 7.1."):
		entries = candidate_share_entries("challenge", results, "ENA")
		assert entries["challenge/ENA/candshare/mean"] == "85.0"
		assert entries["challenge/ENA/candshare/std"] == "7.1"


def test_episode_count_entries_average_episodes_per_environment_over_the_replicates(tmp_path) -> None:
	"""Mean episodes per training environment per agent, from the replicates' live training logs."""
	with step("Arrange: two replicates of one agent (2 environments of 3 and 5 episodes, then 5 and 7)."):
		for name, counts in (("exp_1", (3, 5)), ("exp_2", (5, 7))):
			exp_dir = tmp_path / name
			exp_dir.mkdir()
			envs = ["A"] * counts[0] + ["B"] * counts[1]
			pd.DataFrame({"env_id": envs, "score": 1.0}).to_csv(exp_dir / "live_training_ENA.csv", index=False)

	with step("Act/Assert: (3 + 5 + 5 + 7) / 4 = 5 episodes per environment."):
		assert episode_count_entries("challenge", str(tmp_path), ["ENA"]) == {"challenge/ENA/episodes/perenv": "5"}


def _challenge(reliabilities: dict, replicates: int) -> dict:
	"""A challenge-like Test phase: per agent, a constant-plus-noise reliability over the replicates."""
	rows = []
	for agent, mean in reliabilities.items():
		rows += [(f"exp_{index}", agent, {"Reliability (%)": mean + (index % 5) - 2}) for index in range(replicates)]
	return _results(rows)


def test_family_entries_correct_the_comparisons_against_each_baseline_as_one_holm_family() -> None:
	"""The comparison: ENA against each of three baselines on 50 replicates, Holm over the three."""
	with step("Act: ENA far above all three baselines."):
		entries = family_entries("challenge", _challenge({"A": 50.0, "B": 60.0, "C": 70.0, "ENA": 90.0}, 50), [(name, "ENA") for name in "ABC"])

	with step("Assert: a Holm p per baseline, the family size, and the detectable effect at n = 50."):
		assert all(entries[f"challenge/{name}-vs-ENA/test/rel/pholm"] == "$p<0.001$" for name in "ABC")
		assert entries["challenge/family"] == "3"
		assert entries["challenge/mde"] == f"{detectable_d(50, ALPHA / 3):.2f}"


def _ablation_rows():
	"""Grid: three configurations x 4 seeds; confirmation: two baselines and the chosen configuration on 4 other seeds."""
	grid = pd.DataFrame(
		{
			"excitation": ["Wavelet train (Mexican hat)"] * 4 + ["Wavelet train (db4)"] * 4 + ["Linear chirp"] * 4,
			"features": ["Packets Haar"] * 4 + ["DWT Haar"] * 4 + ["Raw"] * 4,
			"seed": [5, 6, 7, 8] * 3,
			"passes": [True, True, True, True, True, False, True, False, False, False, False, True],
			"changes": [2] * 12,
			"inside": [0] * 12,
			"niches": [3] * 12,
			"min_purity": [0.95] * 12,
			"max_delay": [1] * 12,
			"distinct": [True] * 12,
		}
	)
	confirmation = pd.DataFrame(
		{
			"baseline": ["Transition model, changing behavior"] * 4 + ["Chirp (study), changing behavior"] * 4,
			"seed": [35, 36, 37, 38] * 2,
			"passes": [False] * 4 + [True] * 4,
			"changes": [27, 25, 27, 25, 2, 2, 2, 2],
			"inside": [25, 23, 25, 23, 0, 0, 0, 0],
			"niches": [23, 21, 23, 21, 3, 3, 3, 3],
			"min_purity": [0.17, 0.2, 0.17, 0.2, 0.95, 0.97, 0.95, 0.97],
			"max_delay": [1, 1, 1, 1, 2, 1, 0, 1],
			"distinct": [True] * 8,
		}
	)
	return grid, confirmation


def test_detection_ablation_entries_summarize_baselines_and_the_chosen_chirp() -> None:
	"""Confirmation: means over seeds per baseline, the chosen chirp's pass count, worst delay and purity; grid: seed count."""
	with step("Act: entries from the small grid and confirmation."):
		grid, confirmation = _ablation_rows()
		entries = detection_ablation_entries(grid, confirmation, chosen=("Wavelet train (Mexican hat)", "Packets Haar"))

	with step("Assert: baseline means and the chosen configuration's numbers."):
		assert entries["detbench/transition/changes"] == "26.0" and entries["detbench/transition/niches"] == "22.0"
		assert entries["detbench/transition/purity"] == "18.5"
		assert entries["detbench/chirp/inside"] == "0.0"
		assert entries["detbench/transition/merged"] == "0" and entries["detbench/chirp/merged"] == "0"
		assert entries["detbench/chosen/passes"] == "4" and entries["detbench/confirmseeds"] == "4" and entries["detbench/seeds"] == "4"
		assert entries["detbench/chosen/maxdelay"] == "2" and entries["detbench/chosen/minpurity"] == "95"
		# Seeds on which the chosen chirp confirmed a false change; the chosen excitation's fewest passes over feature types.
		assert entries["detbench/chosen/falseseeds"] == "0" and entries["detbench/chosenexcitation/minpasses"] == "4"


def test_the_chirp_ablation_table_shows_seeds_passing_with_the_chosen_cell_bold() -> None:
	"""Rows: excitations; columns: feature types; cells: seeds passing out of all; the study's choice in bold."""
	with step("Act: the table."):
		grid, _confirmation = _ablation_rows()
		table = chirp_ablation_table(grid, chosen=("Wavelet train (Mexican hat)", "Packets Haar"))

	with step("Assert: header, counts and the bold chosen cell."):
		assert "Packets Haar" in table and "Raw" in table
		assert "\\textbf{4/4}" in table and "2/4" in table and "1/4" in table
		assert "tab:chirp_ablation" in table


def test_mcnemar_p_compares_two_paired_pass_records() -> None:
	"""Exact McNemar test on seed-paired pass/fail records: only the discordant seeds count."""
	with step("Act/Assert: 6 seeds where only a passes -> 2 * 0.5^6; no discordant seed -> 1."):
		assert mcnemar_p([True] * 6, [False] * 6) == pytest.approx(2 * 0.5**6)
		assert mcnemar_p([True, False], [True, False]) == pytest.approx(1.0)
		assert mcnemar_p([True, True, False], [False, True, True]) == pytest.approx(1.0)


def test_detection_ablation_entries_report_the_interval_and_holm_adjusted_paired_comparisons() -> None:
	"""The detection entries report the chirp's interval and its Holm-adjusted paired comparisons."""
	# The chosen chirp's Clopper-Pearson interval on the confirmation seeds; the chirp vs the transition model (confirmation)
	# and the chosen configuration vs the best one without a wavelet train (grid), exact McNemar, Holm-adjusted together;
	# and the screened configuration's grid record.
	with step("Act: entries."):
		grid, confirmation = _ablation_rows()
		entries = detection_ablation_entries(grid, confirmation, chosen=("Wavelet train (Mexican hat)", "Packets Haar"))

	with step("Assert: the interval, the best other configuration, both adjusted p-values and the screened record."):
		assert entries["detbench/chosen/lower"] == "39.8" and entries["detbench/chosen/upper"] == "100.0"
		# A swept-sine excitation prints as a frequency sweep: "chirp" names ENA's probe.
		assert entries["detbench/bestother/excitation"] == "linear sweep" and entries["detbench/bestother/passes"] == "1"
		# vs transition: 4 discordant, all for the chirp -> 0.125; vs best other: 3 discordant, all for the chosen -> 0.25.
		# Holm (2): 0.125 * 2 = 0.25; max(0.25, 0.25 * 1) = 0.25.
		assert entries["detbench/cmp/chirp/p"] == "$p=0.250$" and entries["detbench/cmp/other/p"] == "$p=0.250$"
		assert entries["detbench/screened/passes"] == "2"


def test_clopper_pearson_bounds_a_pass_rate() -> None:
	"""Exact binomial interval: all-pass and none-pass edges, and an interior case."""
	with step("Act/Assert: 30/30, 0/30 and 15/30 at 95%."):
		assert clopper_pearson(30, 30) == pytest.approx((0.025 ** (1 / 30), 1.0))
		assert clopper_pearson(0, 30) == pytest.approx((0.0, 1 - 0.025 ** (1 / 30)))
		low, high = clopper_pearson(15, 30)
		assert low < 0.5 < high


def test_cartpole_check_entries_count_the_seeds_passing() -> None:
	"""CartPole's detector on CartPole's benchmark: seeds meeting the target, out of all."""
	with step("Act/Assert: 2 of 3."):
		entries = cartpole_check_entries(pd.DataFrame({"seed": [35, 36, 37], "passes": [True, True, False]}))
		assert (entries["detbench/cartpole/passes"], entries["detbench/cartpole/seeds"]) == ("2", "3")


def test_selection_comparisons_give_the_planned_family_and_paired_counts() -> None:
	"""Q1 (ENA-Combined vs. NicheMatch) and Q2 (NicheMatch vs. BestTrust): Holm over 2, per pair the replicates lower/higher; each vs. no archive."""
	with step("Arrange: 4 replicates; NicheMatch below ENA-Combined in 3 of them, BestTrust level with NicheMatch, ENA-Plasticity 10 above both."):
		reliability = {
			"ENA-Plasticity": [60.0, 65.0, 55.0, 80.0],
			"ENA-Combined": [90.0, 85.0, 80.0, 60.0],
			"ENA-Combined-NicheMatch": [50.0, 55.0, 45.0, 70.0],
			"ENA-Combined-BestTrust": [50.0, 55.0, 45.0, 70.0],
		}
		metrics = {metric: 0.0 for metric in TEST_METRICS}
		results = _results(
			[
				(f"exp_{index + 1}", agent, {**metrics, "Reliability (%)": value})
				for agent, values in reliability.items()
				for index, value in enumerate(values)
			]
		)

	with step("Act: the selection comparisons."):
		entries = selection_comparisons(results)

	with step("Assert: a family of two with Holm p per pair, and the paired counts."):
		assert entries["selection/family"] == "2"
		assert "selection/ENA-Combined-vs-ENA-Combined-NicheMatch/test/rel/pholm" in entries
		assert "selection/ENA-Combined-NicheMatch-vs-ENA-Combined-BestTrust/test/rel/pholm" in entries
		first = "selection/ENA-Combined-vs-ENA-Combined-NicheMatch/test/rel"
		assert (entries[f"{first}/lower"], entries[f"{first}/higher"], entries[f"{first}/pairs"]) == ("3", "1", "4")
		second = "selection/ENA-Combined-NicheMatch-vs-ENA-Combined-BestTrust/test/rel"
		assert (entries[f"{second}/lower"], entries[f"{second}/higher"], entries[f"{second}/pairs"]) == ("0", "0", "4")

	with step("Assert: each simpler driver against no archive (exploratory, uncorrected): 10 points below."):
		for driver in ("ENA-Combined-NicheMatch", "ENA-Combined-BestTrust"):
			assert entries[f"selection/ENA-Plasticity-vs-{driver}/test/rel/diff"] == f"{MINUS}10.0"
			assert f"selection/ENA-Plasticity-vs-{driver}/test/rel/p" in entries


@pytest.mark.parametrize(
	"variant, skills",
	[("ENA-NoSkill", set()), ("ENA-HoF+EnvDetection", {"Hall of Fame", "Detection"}), ("ENA-Combined", {"Plasticity", "Hall of Fame", "Detection"})],
)
def test_variant_skills_read_the_ablation_s_variant_table(variant, skills) -> None:
	"""The skills a variant switches on come from its row in the ablation's variant table."""
	with step("Act/Assert: the variant's skills."):
		assert variant_skills(variant) == skills


def test_ablation_family_table_lists_every_planned_comparison_with_the_skill_it_adds() -> None:
	"""One row per planned comparison: the skill added, the variant it is added to, and the comparison's numbers."""
	with step("Arrange: the same numbers for every comparison."):
		entries = {"ablation/n": "30"}
		for base, with_b in ABLATION_FAMILY:
			key = f"ablation/{base}-vs-{with_b}/test/rel"
			entries.update({f"{key}/diff": "+1.0", f"{key}/ci/low": "0.5", f"{key}/ci/high": "1.5", f"{key}/d": "0.10", f"{key}/pholm": "$p=0.040$"})

	with step("Act: the table."):
		table = ablation_family_table(entries)

	with step("Assert: every comparison is a row; Plasticity added to ENA-HoF is one of them."):
		assert table.count("+1.0 & 0.5 to 1.5 & 0.10 & $p=0.040$") == len(ABLATION_FAMILY)
		assert "Plasticity & ENA-HoF & +1.0" in table
		assert "\\label{tab:ablation_family}" in table


def test_comparison_table_prints_the_difference_interval_effect_and_holm_p() -> None:
	"""A generic planned-comparison row: two labels, then difference, interval, d_z and Holm-adjusted p."""
	with step("Act: one row."):
		entries = {"k/diff": "+6.0", "k/ci/low": "0.1", "k/ci/high": "12.6", "k/d": "0.48", "k/pholm": "$p=0.141$"}
		table = comparison_table(entries, [("Quadratic", "Reliability", "k")], ["Controller", "Metric"], "Caption", "tab:x")

	with step("Assert: the row and the headers."):
		assert "Quadratic & Reliability & +6.0 & 0.1 to 12.6 & 0.48 & $p=0.141$ \\\\" in table
		assert "\\textbf{Controller}" in table and "\\textbf{Holm}" in table and "\\textbf{$d_z$}" in table


def test_seed_entries_give_the_seeds_of_the_first_and_last_replicate(tmp_path) -> None:
	"""exp_<k> runs experiment k - 1, seeded SEED_OFFSET + k - 1."""
	with step("Arrange: replicates 1, 2 and 10."):
		for number in (1, 2, 10):
			(tmp_path / f"exp_{number}").mkdir()

	with step("Act/Assert: seeds 1000 and 1009."):
		assert seed_entries("study", str(tmp_path)) == {"seeds/study/first": "1000", "seeds/study/last": "1009"}


def test_detection_total_entries_average_each_replicate_s_changes_over_a_phase() -> None:
	"""Changes are summed over a replicate's environments in a phase, then averaged over replicates."""
	with step("Arrange: two replicates, two training environments each."):
		rows = [("e1", "Mars", 1), ("e1", "Earth", 2), ("e2", "Mars", 0), ("e2", "Earth", 1)]
		detection = pd.DataFrame(
			[{"agent": "ENA", "exp": exp, "phase": "train", "env_id": env, "metric": "changes", "value": value} for exp, env, value in rows]
			+ [{"agent": "ENA", "exp": "e1", "phase": "train", "env_id": "Mars", "metric": "unrecognized", "value": 7}]
		)

	with step("Act/Assert: (3 + 1) / 2 changes; other metrics are ignored."):
		assert detection_total_entries("ablation", detection) == {"ablation/ENA/detect/train/changes/total": "2.0"}


@pytest.mark.parametrize(
	"study, metric, expected",
	[("cheetah", "Heavy-Rough Avg", "return"), ("cheetah", "Reliability (%)", "rel"), ("ablation", "Mars-Light Avg", "Mars-Light")],
)
def test_value_slug_prints_only_halfcheetah_s_returns_whole(study, metric, expected) -> None:
	"""HalfCheetah's per-environment returns print as whole numbers; everything else keeps its own format."""
	with step("Act/Assert: the format slug."):
		assert value_slug(study, metric) == expected


def test_archive_size_entries_count_gladiators_and_niches_per_replicate(tmp_path) -> None:
	"""The Hall of Fame at the end of training, from each replicate's niches report: mean, min and max over the replicates."""
	with step("Arrange: two replicates; the archive holds 3 niches of 5, then 2 niches of 5 and 3."):
		header = "Niche ID   | Env Name             | Total Gladiators\n" + "-" * 51 + "\n"
		for name, rows in (
			("exp_1", [(0, "Mars-Light", 5), (1, "Jupiter-Heavy", 5), (2, "Earth-Standard", 5)]),
			("exp_2", [(0, "Mars-Light", 5), (3, "Earth-Standard", 3)]),
		):
			(tmp_path / name).mkdir()
			body = "".join(f"{niche:<10} | {env:<20} | {count:<15}\n" for niche, env, count in rows)
			(tmp_path / name / "niches_ENA.txt").write_text(header + body, encoding="utf-8")

	with step("Act: the entries."):
		entries = archive_size_entries("ablation", str(tmp_path), ["ENA"])

	with step("Assert: 15 and 8 gladiators, 3 and 2 niches."):
		assert (
			entries["ablation/ENA/hof/gladiators/mean"],
			entries["ablation/ENA/hof/gladiators/min"],
			entries["ablation/ENA/hof/gladiators/max"],
		) == ("11.5", "8", "15")
		assert (entries["ablation/ENA/hof/niches/mean"], entries["ablation/ENA/hof/niches/min"], entries["ablation/ENA/hof/niches/max"]) == (
			"2.5",
			"2",
			"3",
		)


def test_welch_total_entries_sum_every_family_s_agreement() -> None:
	"""Every family's Welch agreement and size, summed; other keys are ignored."""
	with step("Act/Assert: two families, 3 of 3 and 1 of 2."):
		entries = {"a/welch/agree": "3", "a/welch/planned": "3", "b/c/welch/agree": "1", "b/c/welch/planned": "2", "a/welch/p": "x"}
		assert welch_total_entries(entries) == {"stats/welch/agree": "4", "stats/welch/planned": "5"}


def test_the_generator_reads_every_study_under_app_outputs() -> None:
	"""Every study the generator reads, the detection benchmark and the SAC-Discrete check included, is under app/outputs/."""
	with step("Arrange: every directory the generator reads its numbers from."):
		read = [*STUDIES.values(), DETECTION_ABLATION_DIR, SACD_DIR]

	with step("Act: the directory each one sits in."):
		parents = {os.path.dirname(directory) for directory in read}

	with step("Assert: all of them sit in app/outputs/."):
		assert parents == {OUTPUTS_DIR}
		assert OUTPUTS_DIR == os.path.join(APP_DIR, "outputs")


@pytest.mark.parametrize("paper", ["latex_ieee", "latex_jair"])
def test_parse_paper_accepts_each_paper_folder(paper) -> None:
	"""The generator writes into one of the two paper folders, named on the command line."""
	with step("Act/Assert: the folder parsed."):
		assert parse_paper(["--paper", paper]) == paper


@pytest.mark.parametrize("argv", [[], ["--paper", "latex"]])
def test_parse_paper_rejects_a_missing_or_unknown_folder(argv) -> None:
	"""No default: writing into the wrong paper's folder must not happen by accident."""
	with step("Act/Assert: argparse exits."):
		with pytest.raises(SystemExit):
			parse_paper(argv)


@pytest.mark.parametrize(
	"paper, caption",
	[
		("latex_ieee", "\\caption{Skill Ablation: Frozen Test (30 Replicates)}"),
		("latex_jair", "\\caption{Skill Ablation: Frozen Test (30 Replicates)}"),
	],
)
def test_write_cases_the_table_caption_for_its_paper(tmp_path, paper, caption) -> None:
	"""Captions are written in sentence case and cased the way each paper wants (both title case); nothing else in the table changes."""
	with step("Arrange: a sentence-case table."):
		table = "\\begin{table}[htbp]\n\\caption{Skill ablation: frozen test (30 replicates)}\n\\label{tab:x}\n\\end{table}\n"
		path = tmp_path / "table.tex"

	with step("Act: write it for the paper."):
		_write(str(path), table, PAPER_CAPTION_CASE[paper])

	with step("Assert: the generated header, the cased caption, the rest as given."):
		lines = path.read_text(encoding="utf-8").splitlines()
		assert lines[0].startswith("% GENERATED by app/src/tools/paper_results.py")
		assert lines[2] == caption
		assert lines[3] == "\\label{tab:x}"
