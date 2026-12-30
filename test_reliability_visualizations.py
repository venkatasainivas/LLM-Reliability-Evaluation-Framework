
from visualizations import (
    plot_reliability_comparison,
    plot_disagreement_analysis,
    plot_failure_distribution
)

results_file = "reports/batch_evaluation_results.csv"
failure_file = "reports/failure_cases.csv"

print("Generating reliability visualizations...")

plot_reliability_comparison(results_file)
plot_disagreement_analysis(results_file)
plot_failure_distribution(failure_file)

print("All reliability visualizations generated!")
